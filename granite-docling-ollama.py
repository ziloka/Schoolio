import os
import re
import json
import time
import base64
import io
from pathlib import Path

from PIL import Image
from huggingface_hub import hf_hub_download
from ultralytics import YOLO
from ollama import Client
import fitz  # pymupdf

INPUT_PDF_DIR = "input_pdfs/"
OUTPUT_DIR = "out/"
OLLAMA_HOST = "http://host.docker.internal:11434"

# Step 1.5: YOLO table cropping
YOLO_REPO = "Armaggheddon/yolo11-document-layout"
YOLO_FILE = "yolo11n_doc_layout.pt"
TABLE_CLASS = "Table"
TABLE_CONFIDENCE = 0.2
CROP_PADDING = 20  # extra pixels around the detected table

# Step 2: VLM for table extraction
DOCLING_MODEL = "ibm/granite-docling:258m"
DOCLING_PROMPT = "<otsl>"

# Step 3: LLM for structured JSON extraction
EXTRACT_MODEL = "granite4:350m"
EXTRACT_PROMPT = """You are given raw OTSL (Optimised Table Structure Language) markup extracted from a syllabus page. Your job is to extract ONLY assignment/homework/project/exam/quiz entries with their due dates.

Return a JSON array of objects with these fields:
- "name": the assignment/task name
- "due_date": the due date as written
- "type": one of "assignment", "exam", "quiz", "project", "homework", "lab", "other"

If there are no assignments on this page, return an empty array: []

Do NOT include lecture topics, readings, or other non-graded items.
Respond with ONLY valid JSON, no explanation.

OTSL content:
"""

# Step 1: Schedule page detection
SCHEDULE_KEYWORDS = [
    "schedule",
    "course calendar",
    "class calendar",
    "tentative calendar",
    "course outline",
]

_SCHEDULE_PATTERN = re.compile(
    "|".join(re.escape(kw) for kw in SCHEDULE_KEYWORDS),
    re.IGNORECASE,
)

_DATE_PATTERN = re.compile(
    r"""
    (?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|
       Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)
    \s+\d{1,2}(?:[,\s]+\d{2,4})?
    |
    \d{1,2}[/\-]\d{1,2}(?:[/\-]\d{2,4})?
    """,
    re.IGNORECASE | re.VERBOSE,
)


def find_schedule_keyword_y(page):
    """Find the y-coordinate of the first schedule keyword on a page.
    Returns the bottom of the keyword's bounding box, or None if not found."""
    for kw in SCHEDULE_KEYWORDS:
        rects = page.search_for(kw, quads=False)
        if rects:
            # Return the bottom y of the first match (lowest point of the keyword)
            return min(r.y1 for r in rects)
    return None


def find_schedule_pages(doc):
    """Step 1: Find schedule pages using keyword + date matching.
    Also stores the keyword y-position for schedule start pages."""
    selected = []
    in_schedule = False

    for page_no in range(len(doc)):
        page = doc[page_no]
        text = page.get_text()
        has_schedule_kw = bool(_SCHEDULE_PATTERN.search(text))
        dates = _DATE_PATTERN.findall(text)

        if has_schedule_kw and dates:
            in_schedule = True
            keyword_y = find_schedule_keyword_y(page)
            selected.append((page_no, "schedule start", keyword_y))
        elif in_schedule and dates:
            selected.append((page_no, "schedule continuation", None))
        elif in_schedule and not dates:
            in_schedule = False

    return selected


def crop_table_region(yolo_model, pil_img, keyword_y_pdf=None, pdf_page=None):
    """Use YOLO to find table bounding boxes below the schedule keyword.

    For 'schedule start' pages: only keep tables whose top edge is below
    the keyword's y-position (filters out unrelated tables above).
    For continuation pages (keyword_y_pdf=None): keep all tables.
    If no table detected, return the full image as fallback."""
    results = yolo_model(pil_img, verbose=False)
    w, h = pil_img.size

    # Convert keyword y from PDF coords to image pixel coords
    keyword_y_px = None
    if keyword_y_pdf is not None and pdf_page is not None:
        # PDF coords and image coords scale by DPI ratio
        # pymupdf default is 72 DPI, we render at 200 DPI
        scale = 200.0 / 72.0
        keyword_y_px = keyword_y_pdf * scale

    table_boxes = []
    for box in results[0].boxes:
        cls_name = results[0].names[int(box.cls)]
        if cls_name == TABLE_CLASS and float(box.conf) >= TABLE_CONFIDENCE:
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            # On schedule start pages, only keep tables below the keyword
            if keyword_y_px is not None and y1 < keyword_y_px:
                continue

            table_boxes.append((x1, y1, x2, y2))

    if not table_boxes:
        return pil_img, False

    # Merge qualifying table boxes into one bounding region
    min_x = max(0, min(b[0] for b in table_boxes) - CROP_PADDING)
    min_y = max(0, min(b[1] for b in table_boxes) - CROP_PADDING)
    max_x = min(w, max(b[2] for b in table_boxes) + CROP_PADDING)
    max_y = min(h, max(b[3] for b in table_boxes) + CROP_PADDING)

    return pil_img.crop((min_x, min_y, max_x, max_y)), True



def pil_to_b64(pil_img):
    """Convert a PIL image to base64-encoded PNG."""
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def extract_otsl(client, images_b64):
    """Step 2: Send images to Granite-Docling VLM, get OTSL markup."""
    response = client.chat(
        model=DOCLING_MODEL,
        messages=[
            {
                "role": "user",
                "content": DOCLING_PROMPT,
                "images": images_b64,
            }
        ],
    )
    return response.message.content


def extract_assignments(client, otsl_text):
    """Step 3: Send OTSL to Granite-4.0 LLM, get structured JSON."""
    response = client.chat(
        model=EXTRACT_MODEL,
        messages=[
            {
                "role": "user",
                "content": EXTRACT_PROMPT + otsl_text,
            }
        ],
        format="json",
    )

    raw = response.message.content.strip()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict):
            for key in parsed:
                if isinstance(parsed[key], list):
                    return parsed[key]
        return []
    except json.JSONDecodeError:
        print(f"    WARNING: Failed to parse LLM JSON output: {raw[:200]}")
        return []


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading YOLO layout model...")
    yolo_model = YOLO(hf_hub_download(
        repo_id=YOLO_REPO, filename=YOLO_FILE, repo_type="model",
    ))

    client = Client(host=OLLAMA_HOST)

    pdf_files = [f for f in os.listdir(INPUT_PDF_DIR) if f.endswith(".pdf")]
    if not pdf_files:
        print(f"No PDFs found in {INPUT_PDF_DIR}")
        return

    for pdf_file in pdf_files:
        pdf_path = os.path.join(INPUT_PDF_DIR, pdf_file)
        stem = Path(pdf_file).stem
        print(f"\nProcessing {pdf_file}...")

        doc = fitz.open(pdf_path)
        print(f"  {len(doc)} pages total")

        # Step 1: Find schedule pages
        schedule_pages = find_schedule_pages(doc)

        selected_set = {p for p, _, _ in schedule_pages}
        for page_no in range(len(doc)):
            if page_no in selected_set:
                reason = next(r for p, r, _ in schedule_pages if p == page_no)
                print(f"  Page {page_no + 1}: {reason}")
            else:
                print(f"  Page {page_no + 1}: skipping")

        if not schedule_pages:
            print("  No schedule pages found.")
            doc.close()
            continue

        # Step 1.5: Crop table regions below keyword
        print(f"\n  Step 1.5: Cropping table regions...")
        cropped_images = []

        for page_no, reason, keyword_y in schedule_pages:
            page = doc[page_no]
            pix = page.get_pixmap(dpi=200)
            pil_img = Image.open(io.BytesIO(pix.tobytes("png")))

            cropped, detected = crop_table_region(
                yolo_model, pil_img,
                keyword_y_pdf=keyword_y,
                pdf_page=page,
            )
            cropped_images.append(cropped)

            if detected and keyword_y is not None:
                status = f"cropped below keyword (y={keyword_y:.0f}) to {cropped.width}x{cropped.height}"
            elif detected:
                status = f"cropped to {cropped.width}x{cropped.height}"
            else:
                status = "no table bbox, using full page"
            print(f"    Page {page_no + 1}: {status}")

        # Save cropped images for debugging
        for i, img in enumerate(cropped_images):
            debug_path = Path(OUTPUT_DIR) / f"{stem}_schedule_page{i}.png"
            img.save(debug_path)

        doc.close()

        # Step 2: VLM → OTSL (single call with all page images)
        print(f"\n  Step 2: Sending {len(cropped_images)} image(s) to Granite-Docling...")
        start = time.time()
        images_b64 = [pil_to_b64(img) for img in cropped_images]
        otsl = extract_otsl(client, images_b64)
        vlm_time = time.time() - start
        print(f"    VLM: {vlm_time:.1f}s")

        otsl_path = Path(OUTPUT_DIR) / f"{stem}_schedule.otsl"
        with open(otsl_path, "w", encoding="utf-8") as f:
            f.write(otsl)

        # Step 3: LLM → JSON
        print(f"  Step 3: Extracting assignments from OTSL...")
        start = time.time()
        assignments = extract_assignments(client, otsl)
        llm_time = time.time() - start
        print(f"    LLM: {llm_time:.1f}s")

        # Save final JSON
        out_path = Path(OUTPUT_DIR) / f"{stem}_assignments.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(assignments, f, indent=2, ensure_ascii=False)

        print(f"\n  Result: {len(assignments)} assignment(s) → {out_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()

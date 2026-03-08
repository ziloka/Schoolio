import os
import re
import json
import time
import base64
import io
import logging
import traceback
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from huggingface_hub import hf_hub_download
from ultralytics import YOLO
from ollama import Client
import torch
import fitz  # pymupdf

# ── Debug toggle ──────────────────────────────────────────────────────
# Set DEBUG=1 environment variable or flip this flag to enable verbose
# logging and annotated debug images.
DEBUG = os.environ.get("DEBUG", "1") == "1"

INPUT_PDF_DIR = "input_pdfs/"
OUTPUT_DIR = "out/"
LOG_FILE = os.path.join(OUTPUT_DIR, "debug.log")

# ── Logging setup ────────────────────────────────────────────────────
# Console gets short messages; the log file gets everything including
# full exception tracebacks.
os.makedirs(OUTPUT_DIR, exist_ok=True)
_logger = logging.getLogger("granite-docling")
_logger.setLevel(logging.DEBUG)
_file_handler = logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8")
_file_handler.setLevel(logging.DEBUG)
_file_handler.setFormatter(logging.Formatter(
    "%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S"
))
_logger.addHandler(_file_handler)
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
    # Named months: "Jan 5", "February 12, 2025", "Aug 21"
    (?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|
       Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)
    \s+\d{1,2}(?:[,\s]+\d{2,4})?
    |
    # Numeric dates: MM/DD, MM/DD/YY, MM-DD-YYYY
    # - month must be 1-12, day must be 1-31
    # - not preceded/followed by digits or decimals (avoids "1-1.5", phone numbers)
    (?<!\d)(?<!\.)                    # no digit or dot before
    (?:0?[1-9]|1[0-2])               # month: 1-12
    [/\-]
    (?:0?[1-9]|[12]\d|3[01])         # day: 1-31
    (?:[/\-]\d{2,4})?                # optional year
    (?!\d)(?!\.\d)                   # no digit or dot+digit after
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Minimum dates a continuation page must have to be included.
# A real schedule page has many dates; a page with just 1-2 stray
# date mentions (e.g. "office hours: 1/15") is not a schedule.
MIN_CONTINUATION_DATES = 3


def dbg(msg):
    """Print a debug message only when DEBUG is enabled.
    Always writes to the log file regardless of DEBUG flag."""
    _logger.debug(msg)
    if DEBUG:
        print(f"    [DEBUG] {msg}")


def log_exception(context, exc):
    """Log a full exception traceback to the log file and print a short
    message to the console."""
    tb = traceback.format_exception(type(exc), exc, exc.__traceback__)
    full_tb = "".join(tb)
    _logger.error(f"{context}\n{full_tb}")
    print(f"    ERROR: {context}: {exc}")
    print(f"    (full traceback written to {LOG_FILE})")


def find_schedule_keyword_y(page):
    """Find the y-coordinate of the first schedule keyword on a page.
    Returns (keyword_y, matched_keyword) or (None, None) if not found."""
    for kw in SCHEDULE_KEYWORDS:
        rects = page.search_for(kw, quads=False)
        if rects:
            y = min(r.y1 for r in rects)
            return y, kw
    return None, None


def find_schedule_pages(doc):
    """Step 1: Find schedule pages using keyword + date matching.

    Returns list of dicts with keys:
        page_no, reason, keyword_y, matched_keyword, date_count,
        sample_dates, running_date_total
    """
    selected = []
    in_schedule = False
    running_date_total = 0

    for page_no in range(len(doc)):
        page = doc[page_no]
        text = page.get_text()
        kw_match = _SCHEDULE_PATTERN.search(text)
        has_schedule_kw = bool(kw_match)
        dates = _DATE_PATTERN.findall(text)

        if has_schedule_kw and dates:
            in_schedule = True
            running_date_total = len(dates)
            keyword_y, matched_kw = find_schedule_keyword_y(page)
            selected.append({
                "page_no": page_no,
                "reason": "schedule start",
                "keyword_y": keyword_y,
                "matched_keyword": matched_kw,
                "date_count": len(dates),
                "sample_dates": dates[:5],
                "running_date_total": running_date_total,
            })
            dbg(f"Page {page_no+1}: SCHEDULE START — keyword '{matched_kw}', "
                f"{len(dates)} dates (e.g. {dates[:3]}), running total: {running_date_total}")
        elif in_schedule and len(dates) >= MIN_CONTINUATION_DATES:
            running_date_total += len(dates)
            selected.append({
                "page_no": page_no,
                "reason": "schedule continuation",
                "keyword_y": None,
                "matched_keyword": None,
                "date_count": len(dates),
                "sample_dates": dates[:5],
                "running_date_total": running_date_total,
            })
            dbg(f"Page {page_no+1}: CONTINUATION — {len(dates)} dates (e.g. {dates[:3]}), "
                f"running total: {running_date_total}")
        elif in_schedule:
            in_schedule = False
            if dates:
                dbg(f"Page {page_no+1}: END of schedule run — only {len(dates)} dates "
                    f"(below threshold of {MIN_CONTINUATION_DATES}): {dates}")
            else:
                dbg(f"Page {page_no+1}: END of schedule run (no dates found)")
            dbg(f"  Schedule run totalled {running_date_total} dates across "
                f"{sum(1 for p in selected if p.get('running_date_total'))} pages")
            running_date_total = 0
        else:
            if has_schedule_kw:
                dbg(f"Page {page_no+1}: has keyword '{kw_match.group()}' but NO dates — skipped")
            elif dates:
                dbg(f"Page {page_no+1}: has {len(dates)} dates but no schedule keyword — skipped "
                    f"(samples: {dates[:3]})")

    return selected


def crop_table_region(yolo_model, pil_img, keyword_y_pdf=None, pdf_page=None, device="cpu"):
    """Use YOLO to find table bounding boxes below the schedule keyword.

    For 'schedule start' pages: only keep tables whose top edge is below
    the keyword's y-position (filters out unrelated tables above).
    For continuation pages (keyword_y_pdf=None): keep all tables.
    If no table detected, return the full image as fallback.

    Returns (cropped_image, detected_bool, yolo_info_dict).
    yolo_info_dict has all_boxes, kept_boxes, rejected_boxes, keyword_y_px
    for debug annotation.
    """
    dbg(f"  YOLO input image size: {pil_img.size}")

    # YOLO was trained at 1280x1280. Resize the image ourselves so YOLO
    # receives a clean 1280-max-dim input, avoiding cuBLAS errors from
    # odd tensor dimensions during internal preprocessing.
    YOLO_IMGSZ = 1280
    w_orig, h_orig = pil_img.size
    if max(w_orig, h_orig) > YOLO_IMGSZ:
        yolo_scale = YOLO_IMGSZ / max(w_orig, h_orig)
        new_w = int(w_orig * yolo_scale)
        new_h = int(h_orig * yolo_scale)
        yolo_img = pil_img.resize((new_w, new_h), Image.LANCZOS)
        dbg(f"  Resized for YOLO: {pil_img.size} → {yolo_img.size}")
    else:
        yolo_scale = 1.0
        yolo_img = pil_img

    try:
        results = yolo_model(yolo_img, verbose=False, device=device, imgsz=YOLO_IMGSZ)
    except RuntimeError as e:
        log_exception(f"YOLO inference failed on {device} (image {yolo_img.size})", e)
        empty_info = {"all_boxes": [], "kept_boxes": [], "rejected_boxes": [],
                      "keyword_y_px": None, "error": str(e)}
        return pil_img, False, empty_info
    w, h = pil_img.size  # original full-res dimensions

    # Convert keyword y from PDF coords to image pixel coords
    keyword_y_px = None
    if keyword_y_pdf is not None and pdf_page is not None:
        scale = 200.0 / 72.0
        keyword_y_px = keyword_y_pdf * scale

    all_boxes = []
    kept_boxes = []
    rejected_boxes = []

    for box in results[0].boxes:
        cls_name = results[0].names[int(box.cls)]
        conf = float(box.conf)
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        # Scale YOLO coords back to original image dimensions
        if yolo_scale != 1.0:
            x1 /= yolo_scale; y1 /= yolo_scale
            x2 /= yolo_scale; y2 /= yolo_scale
        box_info = {
            "cls": cls_name, "conf": conf,
            "bbox": (x1, y1, x2, y2),
        }
        all_boxes.append(box_info)

        if cls_name == TABLE_CLASS and conf >= TABLE_CONFIDENCE:
            if keyword_y_px is not None and y1 < keyword_y_px:
                box_info["reject_reason"] = "above keyword line"
                rejected_boxes.append(box_info)
                continue
            kept_boxes.append(box_info)
        elif cls_name == TABLE_CLASS:
            box_info["reject_reason"] = f"low confidence ({conf:.2f} < {TABLE_CONFIDENCE})"
            rejected_boxes.append(box_info)

    yolo_info = {
        "all_boxes": all_boxes,
        "kept_boxes": kept_boxes,
        "rejected_boxes": rejected_boxes,
        "keyword_y_px": keyword_y_px,
    }

    if DEBUG:
        dbg(f"  YOLO found {len(all_boxes)} objects total, "
            f"{len(kept_boxes)} table(s) kept, {len(rejected_boxes)} rejected")
        for b in rejected_boxes:
            dbg(f"    rejected table: {b['reject_reason']} "
                f"conf={b['conf']:.2f} bbox={b['bbox']}")

    if not kept_boxes:
        return pil_img, False, yolo_info

    # Merge qualifying table boxes into one bounding region
    boxes = [b["bbox"] for b in kept_boxes]
    min_x = max(0, min(b[0] for b in boxes) - CROP_PADDING)
    min_y = max(0, min(b[1] for b in boxes) - CROP_PADDING)
    max_x = min(w, max(b[2] for b in boxes) + CROP_PADDING)
    max_y = min(h, max(b[3] for b in boxes) + CROP_PADDING)

    return pil_img.crop((min_x, min_y, max_x, max_y)), True, yolo_info



def _get_debug_font(size=16):
    """Try to load a TrueType font; fall back to default bitmap font."""
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        try:
            return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
        except OSError:
            return ImageFont.load_default()


def _find_keyword_rects(pdf_page):
    """Return list of (fitz.Rect, keyword_text) for all schedule keywords on a page."""
    rects = []
    for kw in SCHEDULE_KEYWORDS:
        for r in pdf_page.search_for(kw, quads=False):
            rects.append((r, kw))
    return rects


def _find_date_rects(pdf_page):
    """Return list of (fitz.Rect, date_text) for all date patterns on a page."""
    rects = []
    text_page = pdf_page.get_textpage()
    for m in _DATE_PATTERN.finditer(pdf_page.get_text()):
        date_str = m.group()
        # search_for on the text page to locate it spatially
        for r in pdf_page.search_for(date_str, quads=False):
            rects.append((r, date_str))
            break  # one rect per match is enough
    return rects


def _pdf_rect_to_img(rect, dpi_scale=200.0 / 72.0):
    """Convert a PyMuPDF Rect (72 DPI coords) to image pixel coords (200 DPI)."""
    return (
        rect.x0 * dpi_scale,
        rect.y0 * dpi_scale,
        rect.x1 * dpi_scale,
        rect.y1 * dpi_scale,
    )


def _draw_label_badge(draw, x, y, label, bg_color, font, padding=6):
    """Draw a label as white text on a filled colored rectangle.

    Returns (width, height) of the badge so callers can position
    subsequent elements.
    """
    bbox = draw.textbbox((x, y), label, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    rx1 = x - padding
    ry1 = y - padding
    rx2 = x + tw + padding
    ry2 = y + th + padding
    draw.rectangle([rx1, ry1, rx2, ry2], fill=bg_color)
    draw.text((x, y), label, fill="white", font=font)
    return tw + padding * 2, th + padding * 2


def annotate_debug_image(pil_img, page_info, yolo_info, pdf_page=None):
    """Step 1 debug: page selection visualization.

    Shows why a page was included — highlights matched keywords and dates
    with labels placed in the margins so they don't overlap page text.

    The original page content is faded so annotations stand out.
    """
    # ── Add right margin for labels ──
    MARGIN_W = 300
    img = pil_img.copy().convert("RGBA")
    expanded = Image.new("RGBA", (img.width + MARGIN_W, img.height), (240, 240, 240, 255))
    expanded.paste(img, (0, 0))

    # Fade the page content
    white_overlay = Image.new("RGBA", (img.width, img.height), (255, 255, 255, 140))
    expanded.paste(
        Image.alpha_composite(img, white_overlay),
        (0, 0),
    )
    img = expanded.convert("RGB")

    draw = ImageDraw.Draw(img)
    font = _get_debug_font(28)
    label_font = _get_debug_font(22)

    DARK_BLUE = (0, 0, 160)
    DATE_COLOR = (0, 60, 180)
    page_w = pil_img.width  # original page width (before margin)

    # ── Highlight keywords and dates ──
    if pdf_page is not None:
        # Keywords → dark blue box around text, badge label in margin
        for rect, kw_text in _find_keyword_rects(pdf_page):
            x1, y1, x2, y2 = _pdf_rect_to_img(rect)
            draw.rectangle([x1 - 4, y1 - 4, x2 + 4, y2 + 4], outline=DARK_BLUE, width=4)
            mid_y = (y1 + y2) / 2
            label_x = page_w + 20
            draw.line([(x2 + 4, mid_y), (label_x - 4, mid_y)], fill=DARK_BLUE, width=2)
            _draw_label_badge(draw, label_x, mid_y - 14, f'KEYWORD: "{kw_text}"',
                              DARK_BLUE, label_font)

        # Dates → lighter blue box around text, badge label in margin
        date_rects = _find_date_rects(pdf_page)
        for i, (rect, date_text) in enumerate(date_rects):
            x1, y1, x2, y2 = _pdf_rect_to_img(rect)
            draw.rectangle([x1 - 3, y1 - 3, x2 + 3, y2 + 3], outline=DATE_COLOR, width=3)
            # Only label first and last date to avoid clutter
            if i == 0 or i == len(date_rects) - 1:
                mid_y = (y1 + y2) / 2
                label_x = page_w + 20
                suffix = " (first)" if i == 0 else f" (last, #{len(date_rects)})"
                draw.line([(x2 + 3, mid_y), (label_x - 4, mid_y)], fill=DATE_COLOR, width=2)
                _draw_label_badge(draw, label_x, mid_y - 14, f"DATE: {date_text}{suffix}",
                                  DATE_COLOR, label_font)

    # ── Top banner with inclusion reason ──
    reason = page_info["reason"]
    kw = page_info.get("matched_keyword") or ""
    n_dates = page_info["date_count"]
    samples = ", ".join(page_info["sample_dates"][:3])
    running_total = page_info.get("running_date_total", n_dates)

    banner_lines = [
        f"STEP 1 DEBUG — Page Selection",
        f"INCLUDED: {reason}",
        f"Keyword: '{kw}'   Dates on page: {n_dates}   Running total: {running_total}",
    ]
    if samples:
        banner_lines.append(f"Sample dates: {samples}")

    # Semi-transparent banner background
    line_h = 38
    banner_h = line_h * len(banner_lines) + 16
    overlay = Image.new("RGBA", (img.width, banner_h), (0, 0, 0, 200))
    img.paste(Image.blend(
        img.crop((0, 0, img.width, banner_h)).convert("RGBA"),
        overlay, 0.75,
    ).convert("RGB"), (0, 0))

    y_text = 10
    for line in banner_lines:
        draw.text((14, y_text), line, fill="white", font=font)
        y_text += line_h

    # ── Legend in bottom-right margin ──
    legend_y = img.height - 130
    _draw_label_badge(draw, page_w + 20, legend_y, "LEGEND", (60, 60, 60), label_font)
    legend_y += 40
    _draw_label_badge(draw, page_w + 20, legend_y, "keyword match", DARK_BLUE, label_font)
    legend_y += 36
    _draw_label_badge(draw, page_w + 20, legend_y, "date match", DATE_COLOR, label_font)

    return img


def annotate_yolo_crop(pil_img, yolo_info, crop_size, detected):
    """Step 1.5 debug: YOLO table detection visualization.

    Shows all YOLO detections with bounding boxes and the keyword
    cut-off line. Labels are placed in a right margin.
    """
    MARGIN_W = 300
    img = pil_img.copy().convert("RGBA")
    expanded = Image.new("RGBA", (img.width + MARGIN_W, img.height), (240, 240, 240, 255))
    expanded.paste(img, (0, 0))

    # Fade
    white_overlay = Image.new("RGBA", (img.width, img.height), (255, 255, 255, 140))
    expanded.paste(Image.alpha_composite(img, white_overlay), (0, 0))
    img = expanded.convert("RGB")

    draw = ImageDraw.Draw(img)
    font = _get_debug_font(28)
    label_font = _get_debug_font(22)
    page_w = pil_img.width

    # ── Top banner ──
    kept_n = len(yolo_info.get("kept_boxes", []))
    rejected_n = len(yolo_info.get("rejected_boxes", []))
    total_n = len(yolo_info.get("all_boxes", []))

    banner_lines = [
        f"STEP 1.5 DEBUG — YOLO Table Detection",
        f"Objects detected: {total_n}   Tables kept: {kept_n}   Rejected: {rejected_n}",
    ]
    if detected:
        banner_lines.append(f"Crop result: {crop_size[0]}x{crop_size[1]}")
    else:
        banner_lines.append("No table found — using full page")

    line_h = 38
    banner_h = line_h * len(banner_lines) + 16
    overlay = Image.new("RGBA", (img.width, banner_h), (0, 0, 0, 200))
    img.paste(Image.blend(
        img.crop((0, 0, img.width, banner_h)).convert("RGBA"),
        overlay, 0.75,
    ).convert("RGB"), (0, 0))

    y_text = 10
    for line in banner_lines:
        draw.text((14, y_text), line, fill="white", font=font)
        y_text += line_h

    # ── Keyword y cut-off line ──
    ORANGE = (220, 120, 0)
    ky = yolo_info.get("keyword_y_px")
    if ky is not None:
        draw.line([(0, ky), (page_w, ky)], fill=ORANGE, width=4)
        label_x = page_w + 20
        _draw_label_badge(draw, label_x, ky - 14, f"keyword cutoff y={ky:.0f}px",
                          ORANGE, label_font)

    # ── YOLO boxes with badge labels in margin ──
    KEPT_COLOR = (0, 140, 0)
    REJECTED_COLOR = (190, 0, 0)
    OTHER_COLOR = (100, 100, 100)

    for b in yolo_info.get("all_boxes", []):
        x1, y1, x2, y2 = b["bbox"]
        cls = b["cls"]
        conf = b["conf"]

        if b in yolo_info.get("kept_boxes", []):
            color = KEPT_COLOR
            label = f"{cls} {conf:.2f} KEPT"
        elif b in yolo_info.get("rejected_boxes", []):
            color = REJECTED_COLOR
            label = f"{cls} {conf:.2f} REJ: {b.get('reject_reason', '?')}"
        else:
            color = OTHER_COLOR
            label = f"{cls} {conf:.2f}"

        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        # Badge label in right margin with connecting line
        mid_y = (y1 + y2) / 2
        label_x = page_w + 20
        draw.line([(x2 + 2, mid_y), (label_x - 4, mid_y)], fill=color, width=2)
        _draw_label_badge(draw, label_x, mid_y - 14, label, color, label_font)

    # ── Legend ──
    legend_y = img.height - 180
    _draw_label_badge(draw, page_w + 20, legend_y, "LEGEND", (60, 60, 60), label_font)
    legend_y += 40
    for color, text in [
        (KEPT_COLOR, "table kept"),
        (REJECTED_COLOR, "table rejected"),
        (OTHER_COLOR, "other object"),
        (ORANGE, "keyword cutoff"),
    ]:
        _draw_label_badge(draw, page_w + 20, legend_y, text, color, label_font)
        legend_y += 36

    return img


def pil_to_b64(pil_img):
    """Convert a PIL image to base64-encoded PNG."""
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def extract_otsl(client, images_b64):
    """Step 2: Send images to Granite-Docling VLM, get OTSL markup."""
    dbg(f"  Sending {len(images_b64)} image(s) to Granite-Docling "
        f"(sizes: {[len(b)//1024 for b in images_b64]} KB)")
    try:
        response = client.chat(
            model=DOCLING_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": DOCLING_PROMPT,
                    "images": images_b64,
                }
            ],
            options={
                "num_gpu": 99,          # offload all layers to GPU
                "num_batch": 1024,      # larger batch = faster prompt eval
                "num_ctx": 8192,        # context window for longer tables
            },
        )
    except Exception as e:
        log_exception("Ollama VLM call failed", e)
        raise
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
        options={
            "num_gpu": 99,
            "num_batch": 1024,
        },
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
    except json.JSONDecodeError as e:
        log_exception(f"Failed to parse LLM JSON output: {raw[:500]}", e)
        return []


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"  Log file: {LOG_FILE}")
    if DEBUG:
        print("=" * 60)
        print("  DEBUG MODE ON  (set DEBUG=0 to disable)")
        print("=" * 60)

    # Log session info
    _logger.info("=" * 60)
    _logger.info("Session started")
    _logger.info(f"DEBUG={DEBUG}")
    _logger.info(f"torch={torch.__version__}, cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        _logger.info(f"GPU: {torch.cuda.get_device_name(0)}, "
                      f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    _logger.info("=" * 60)

    if torch.cuda.is_available():
        print(f"  CUDA available: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        print("  CUDA not available")

    # YOLO11n is tiny (6.3 GFLOPs / 6 MB) — runs fast on CPU and keeps
    # GPU VRAM fully available for the Ollama VLM/LLM models.
    yolo_device = "cpu"
    print("Loading YOLO layout model...")
    yolo_model = YOLO(hf_hub_download(
        repo_id=YOLO_REPO, filename=YOLO_FILE, repo_type="model",
    ))
    print(f"  YOLO device: {yolo_device} (intentional — saves VRAM for Ollama)")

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

        selected_set = {p["page_no"] for p in schedule_pages}
        for page_no in range(len(doc)):
            if page_no in selected_set:
                info = next(p for p in schedule_pages if p["page_no"] == page_no)
                detail = info["reason"]
                if info.get("matched_keyword"):
                    detail += f" (keyword='{info['matched_keyword']}')"
                detail += f", {info['date_count']} dates (running total: {info['running_date_total']})"
                print(f"  Page {page_no + 1}: {detail}")
            else:
                print(f"  Page {page_no + 1}: skipping")

        if not schedule_pages:
            print("  No schedule pages found.")
            doc.close()
            continue

        # Step 1.5: Crop table regions below keyword
        print(f"\n  Step 1.5: Cropping table regions...")
        cropped_images = []

        for page_info in schedule_pages:
            page_no = page_info["page_no"]
            keyword_y = page_info["keyword_y"]
            page = doc[page_no]
            pix = page.get_pixmap(dpi=200)
            pil_img = Image.open(io.BytesIO(pix.tobytes("png")))

            cropped, detected, yolo_info = crop_table_region(
                yolo_model, pil_img,
                keyword_y_pdf=keyword_y,
                pdf_page=page,
                device=yolo_device,
            )
            cropped_images.append(cropped)

            if detected and keyword_y is not None:
                status = f"cropped below keyword (y={keyword_y:.0f}) to {cropped.width}x{cropped.height}"
            elif detected:
                status = f"cropped to {cropped.width}x{cropped.height}"
            else:
                status = "no table bbox, using full page"
            print(f"    Page {page_no + 1}: {status}")

            # Save cropped image (what gets sent to VLM)
            crop_path = Path(OUTPUT_DIR) / f"{stem}_step2_vlm_input_page{page_no + 1}.png"
            cropped.save(crop_path)
            dbg(f"Step 2 VLM input: page {page_no + 1}, {cropped.size} → {crop_path}")

            if DEBUG:
                # Step 1 debug: page selection (keywords, dates, inclusion reason)
                annotated = annotate_debug_image(pil_img, page_info, yolo_info, pdf_page=page)
                debug_path = Path(OUTPUT_DIR) / f"{stem}_step1_page_selection_page{page_no + 1}.png"
                annotated.save(debug_path)
                dbg(f"Step 1 debug image → {debug_path}")

                # Step 1.5 debug: YOLO crop overlay on full page
                yolo_debug = annotate_yolo_crop(pil_img, yolo_info, cropped.size, detected)
                yolo_path = Path(OUTPUT_DIR) / f"{stem}_step1.5_yolo_crop_page{page_no + 1}.png"
                yolo_debug.save(yolo_path)
                dbg(f"Step 1.5 debug image → {yolo_path}")

        doc.close()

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

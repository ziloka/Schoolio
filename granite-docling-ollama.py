import os
import re
import time
import base64
from pathlib import Path

from ollama import Client
import fitz  # pymupdf

INPUT_PDF_DIR = "input_pdfs/"
OUTPUT_DIR = "out/"
OLLAMA_HOST = "http://host.docker.internal:11434"
MODEL = "ibm/granite-docling:258m"
PROMPT = "<otsl>"

# A "schedule" heading triggers inclusion of that page + all following pages
# that contain dates (the schedule table continuation)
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


def find_schedule_pages(doc):
    """Find schedule pages: from the first 'schedule' heading through all
    subsequent pages that contain dates (the table continuation)."""
    page_count = len(doc)
    selected = []
    in_schedule = False

    for page_no in range(page_count):
        page = doc[page_no]
        text = page.get_text()
        has_schedule_kw = bool(_SCHEDULE_PATTERN.search(text))
        dates = _DATE_PATTERN.findall(text)

        if has_schedule_kw and dates:
            # Schedule section starts here
            in_schedule = True
            selected.append((page_no, "schedule start"))
        elif in_schedule and dates:
            # Continuation of schedule table (has dates, follows a schedule page)
            selected.append((page_no, "schedule continuation"))
        elif in_schedule and not dates:
            # No more dates — schedule section ended
            in_schedule = False

    return selected


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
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

        schedule_pages = find_schedule_pages(doc)

        for page_no, reason in schedule_pages:
            print(f"  Page {page_no + 1}: {reason}")

        # Log skipped pages
        selected_set = {p for p, _ in schedule_pages}
        for page_no in range(len(doc)):
            if page_no not in selected_set:
                print(f"  Page {page_no + 1}: skipping")

        if not schedule_pages:
            print("  No schedule pages found.")
            doc.close()
            continue

        print(f"  Sending {len(schedule_pages)} page(s) to Granite-Docling...")

        for page_no, _ in schedule_pages:
            page = doc[page_no]
            pix = page.get_pixmap(dpi=200)
            img_b64 = base64.b64encode(pix.tobytes("png")).decode()
            start = time.time()

            response = client.chat(
                model=MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": PROMPT,
                        "images": [img_b64],
                    }
                ],
            )

            result = response.message.content
            out_path = Path(OUTPUT_DIR) / f"{stem}_page_{page_no + 1}.txt"
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(result)

            print(f"    Page {page_no + 1}: {time.time() - start:.1f}s")

        doc.close()

    print("\nDone.")


if __name__ == "__main__":
    main()

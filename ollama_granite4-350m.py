import re
import sys
import os
import fitz  # pymupdf
from ollama import Client

client = Client(host="http://host.docker.internal:11434")

# ── Schedule page detection (ported from granite-docling-ollama.py) ──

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

MIN_CONTINUATION_DATES = 3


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
    """Find schedule pages using keyword + date matching.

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
        elif in_schedule:
            in_schedule = False
            running_date_total = 0

    return selected


def extract_schedule_text(doc, schedule_pages):
    """Extract text from only the identified schedule pages."""
    texts = []
    for page_info in schedule_pages:
        page = doc[page_info["page_no"]]
        text = page.get_text()

        # For schedule start pages, only keep text below the keyword
        keyword_y = page_info.get("keyword_y")
        if keyword_y is not None:
            blocks = page.get_text("blocks")
            text = "\n".join(
                b[4] for b in blocks if b[1] >= keyword_y
            )

        texts.append(text.strip())
    return "\n\n".join(texts)


def main():
    # Accept PDF path as CLI arg, or default to processing all PDFs in input_pdfs/
    if len(sys.argv) > 1:
        pdf_files = [sys.argv[1]]
    else:
        input_dir = "./input_pdfs"
        pdf_files = [
            os.path.join(input_dir, f)
            for f in os.listdir(input_dir)
            if f.lower().endswith(".pdf")
        ]
        if not pdf_files:
            print(f"No PDFs found in {input_dir}")
            return

    for pdf_file in pdf_files:
        print(f"\nProcessing {pdf_file}...")
        doc = fitz.open(pdf_file)
        print(f"  {len(doc)} pages total")

        # Step 1: Find schedule pages
        schedule_pages = find_schedule_pages(doc)
        page_nums = [p["page_no"] + 1 for p in schedule_pages]
        print(f"  Schedule pages: {page_nums} ({len(schedule_pages)} of {len(doc)})")

        if not schedule_pages:
            print("  No schedule pages found.")
            doc.close()
            continue

        # Step 2: Extract text from schedule pages only
        schedule_text = extract_schedule_text(doc, schedule_pages)
        doc.close()

        # Step 3: Send to LLM
        # https://www.promptingguide.ai/guides/context-engineering-guide
        print(f"  Sending {len(schedule_text)} chars to model...")
        try:
            response = client.chat(
                model="granite4:350m",
                messages=[{
                    'role': 'user',
                    'content': (
                        "Extract every graded item from this course schedule. "
                        "Include ALL assignments, quizzes, exams, labs, projects, and homework.\n\n"
                        "For each item return: \"name\" (the task name), "
                        "\"due_date\" (the date as MM/DD like \"1/28\" or \"2/4\"), "
                        "\"type\" (assignment/quiz/exam/lab/project/homework).\n\n"
                        "Return {\"assignments\": [...all items...]}. "
                        "List EVERY graded item from EVERY week. Do not skip any.\n\n"
                        f"{schedule_text}"
                    )
                }],
                think=False,
                format="json",
                options={
                    "top_p": 0.1,
                    "temperature": 0
                }
            )
            print(response['message']['content'])
            print(f"  Took {response['total_duration'] / 1e9:.1f}s")
        except Exception as e:
            print(f"  Error communicating with Ollama: {e}")

    print("\nDone.")


if __name__ == "__main__":
    main()

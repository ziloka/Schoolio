from __future__ import annotations

import os
import re
from typing import Any

import fitz
from pydantic import BaseModel


class GradedItem(BaseModel):
    name: str
    due_date: str  # MM/DD format
    type: str
    course_code: str = ""


class ExtractionResult(BaseModel):
    items: list[GradedItem]
    course_code: str = ""


SCHEDULE_KEYWORDS = [
    "schedule",
    "course calendar",
    "class calendar",
    "tentative calendar",
    "course outline",
    "weekly schedule",
    "weekly topics",
    "assignments due",
    "due dates",
]

_SCHEDULE_PATTERN = re.compile(
    r"\b(?:" + "|".join(re.escape(kw) for kw in SCHEDULE_KEYWORDS) + r")\b",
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

# Matches bullet/numbered list items: "- foo", "• foo", "1. foo", "2) foo"
_LIST_MARKER_PATTERN = re.compile(r"^\s*(?:[-•*▪◦]|\d+[.):])\s+\S", re.MULTILINE)


def _has_list_structure(text: str) -> bool:
    """Return True if the page contains bullet or numbered list items."""
    return bool(_LIST_MARKER_PATTERN.search(text))


def find_schedule_keyword_y(page: fitz.Page) -> tuple[float | None, str | None]:
    """Find the y-coordinate of the first schedule keyword on a page.
    Returns (keyword_y, matched_keyword) or (None, None) if not found."""
    for kw in SCHEDULE_KEYWORDS:
        rects = page.search_for(kw, quads=False)
        if rects:
            y = min(r.y1 for r in rects)
            return y, kw
    return None, None


def find_schedule_pages(doc: fitz.Document) -> list[dict[str, Any]]:
    """Find the best continuous run of schedule pages.

    Collects all continuous runs (started by a keyword+dates page,
    continued by pages with >= MIN_CONTINUATION_DATES), then returns
    only the run with the highest total date count.

    Returns list of dicts with keys:
        page_no, reason, keyword_y, matched_keyword, date_count,
        sample_dates, running_date_total
    """
    runs: list[tuple[int, list[dict[str, Any]]]] = []
    current_run: list[dict[str, Any]] = []
    in_schedule = False
    running_date_total = 0

    for page_no in range(len(doc)):
        page = doc[page_no]
        text = page.get_text()
        kw_match = _SCHEDULE_PATTERN.search(text)
        has_schedule_kw = bool(kw_match)
        dates = _DATE_PATTERN.findall(text)

        if has_schedule_kw and dates:
            # Finish any previous run before starting a new one
            if current_run:
                runs.append((running_date_total, current_run))
            in_schedule = True
            running_date_total = len(dates)
            keyword_y, matched_kw = find_schedule_keyword_y(page)
            current_run = [
                {
                    "page_no": page_no,
                    "reason": "schedule start",
                    "keyword_y": keyword_y,
                    "matched_keyword": matched_kw,
                    "date_count": len(dates),
                    "sample_dates": dates[:5],
                    "running_date_total": running_date_total,
                }
            ]
        elif in_schedule and (len(dates) >= MIN_CONTINUATION_DATES or (dates and _has_list_structure(text))):
            running_date_total += len(dates)
            current_run.append(
                {
                    "page_no": page_no,
                    "reason": "schedule continuation",
                    "keyword_y": None,
                    "matched_keyword": None,
                    "date_count": len(dates),
                    "sample_dates": dates[:5],
                    "running_date_total": running_date_total,
                }
            )
        elif in_schedule:
            runs.append((running_date_total, current_run))
            current_run = []
            in_schedule = False
            running_date_total = 0

    # Don't forget the last run
    if current_run:
        runs.append((running_date_total, current_run))

    if not runs:
        return []

    # Pick the run with the most total dates
    best_total, best_run = max(runs, key=lambda r: r[0])
    return best_run


def _extract_page_text(page: fitz.Page, keyword_y: float | None = None) -> str:
    """Extract text from a page using PyMuPDF.

    keyword_y, if given, clips extraction to content below that line.
    """
    clip = None
    if keyword_y is not None:
        clip = fitz.Rect(0, keyword_y, page.rect.width, page.rect.height)
    return str(page.get_text(clip=clip))


def extract_schedule_text(doc: fitz.Document, schedule_pages: list[dict[str, Any]]) -> str:
    """Extract text from only the identified schedule pages."""
    texts = []
    for page_info in schedule_pages:
        page = doc[page_info["page_no"]]
        text = _extract_page_text(page, keyword_y=page_info.get("keyword_y"))
        texts.append(text.strip())
    return "\n\n".join(texts)


EXTRACT_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "extract_graded_items",
        "description": "Extract all graded items from the course schedule or syllabus text.",
        "parameters": {
            "type": "object",
            "properties": {
                "course_code": {
                    "type": "string",
                    "description": "Course code/number found in the document (e.g. 'CMSC 331', 'MATH 141', 'STAT 355'). Use the exact course code from the syllabus header.",
                },
                "items": {
                    "type": "array",
                    "description": "Every graded item found in the schedule",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "description": "Name of the graded item"},
                            "due_date": {
                                "type": "string",
                                "description": "Due date in MM/DD format, e.g. '1/28' or '2/4'. If only a month is given, use the 15th. If no date is found, use 'TBD'.",
                            },
                            "type": {
                                "type": "string",
                                "description": "Item type: assignment, quiz, exam, lab, project, homework, essay, paper, discussion, participation, or other",
                            },
                        },
                        "required": ["name", "due_date", "type"],
                    },
                },
            },
            "required": ["course_code", "items"],
        },
    },
}


def save_debug_pages(
    doc: fitz.Document,
    schedule_pages: list[dict[str, Any]],
    pdf_path: str,
    output_dir: str = "debug_output",
    dpi: int = 150,
) -> None:
    """Render annotated debug images for schedule pages only.

    The keyword crop line is drawn in red. Detected dates are highlighted
    in yellow. Each page gets a green border and a label with its reason
    and date count.
    """
    if not schedule_pages:
        print("  No schedule pages to debug.")
        return

    os.makedirs(output_dir, exist_ok=True)
    basename = os.path.splitext(os.path.basename(pdf_path))[0]

    for info in schedule_pages:
        page_no = info["page_no"]
        page = doc[page_no]

        # Draw keyword crop line (red)
        if info.get("keyword_y") is not None:
            y = info["keyword_y"]
            page.draw_line(
                (0, y),
                (page.rect.width, y),
                color=(1, 0, 0),
                width=2,
            )
            page.insert_text(
                (4, y - 4),
                f'keyword: "{info.get("matched_keyword", "?")}" — crop line',
                fontsize=9,
                color=(1, 0, 0),
            )

        # Highlight date matches (yellow boxes)
        text = page.get_text()
        for m in _DATE_PATTERN.finditer(text):
            rects = page.search_for(m.group())
            for r in rects:
                page.draw_rect(r, color=(0.8, 0.7, 0), width=0.5)

        # Green border
        page.draw_rect(page.rect, color=(0, 0.7, 0), width=3)

        # Label in top-left
        reason = info.get("reason", "schedule")
        date_count = info.get("date_count", "?")
        label = f"[SCHEDULE: {reason}, {date_count} dates]"
        page.insert_text((8, 14), label, fontsize=10, color=(0, 0.5, 0))

        # Render to PNG
        pix = page.get_pixmap(dpi=dpi)
        out_path = os.path.join(output_dir, f"{basename}_p{page_no + 1}.png")
        pix.save(out_path)

    print(f"  Debug images saved to {output_dir}/ ({len(schedule_pages)} pages)")

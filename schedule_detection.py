import re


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
    """Find the best continuous run of schedule pages.

    Collects all continuous runs (started by a keyword+dates page,
    continued by pages with >= MIN_CONTINUATION_DATES), then returns
    only the run with the highest total date count.

    Returns list of dicts with keys:
        page_no, reason, keyword_y, matched_keyword, date_count,
        sample_dates, running_date_total
    """
    runs = []          # list of (total_dates, [page_dicts])
    current_run = []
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
            current_run = [{
                "page_no": page_no,
                "reason": "schedule start",
                "keyword_y": keyword_y,
                "matched_keyword": matched_kw,
                "date_count": len(dates),
                "sample_dates": dates[:5],
                "running_date_total": running_date_total,
            }]
        elif in_schedule and len(dates) >= MIN_CONTINUATION_DATES:
            running_date_total += len(dates)
            current_run.append({
                "page_no": page_no,
                "reason": "schedule continuation",
                "keyword_y": None,
                "matched_keyword": None,
                "date_count": len(dates),
                "sample_dates": dates[:5],
                "running_date_total": running_date_total,
            })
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

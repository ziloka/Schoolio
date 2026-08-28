from __future__ import annotations

import json
import logging
import os
import re

import fitz
from openai import OpenAI

from schoolio.schedule_detection import (
    EXTRACT_TOOL,
    GradedItem,
    extract_schedule_text,
    find_schedule_pages,
)
from schoolio.sync.config import SyncConfig

logger = logging.getLogger("schoolio.sync.parser")


def _infer_course_code(filename: str) -> str:
    stem = os.path.splitext(os.path.basename(filename))[0]
    patterns = [
        r"([A-Z]{2,4}\s*\d{3}[A-Z]?\b)",
        r"([A-Z]{2,4}\d{3}[A-Z]?\b)",
    ]
    for p in patterns:
        m = re.search(p, stem, re.IGNORECASE)
        if m:
            code = m.group(1).upper().replace(" ", "")
            if len(code) >= 5:
                return code
    return ""


def parse_syllabi(pdf_paths: list[str], config: SyncConfig) -> list[GradedItem]:
    client = OpenAI(base_url=config.llm_base_url, api_key=config.llm_api_key)
    all_items: list[GradedItem] = []

    for path in pdf_paths:
        logger.info("Parsing: %s", path)
        try:
            items = _parse_one_pdf(path, client, config.llm_model)
            all_items.extend(items)
            logger.info("  Extracted %d items from %s", len(items), os.path.basename(path))
        except Exception as e:
            logger.warning("  Failed to parse %s: %s", path, e)

    return all_items


def _parse_one_pdf(pdf_path: str, client: OpenAI, model: str) -> list[GradedItem]:
    doc = fitz.open(pdf_path)

    schedule_pages = find_schedule_pages(doc)
    if not schedule_pages:
        logger.info("  No schedule pages found, extracting full text")
        full_text = ""
        for page in doc:
            full_text += page.get_text() + "\n"
    else:
        full_text = extract_schedule_text(doc, schedule_pages)

    doc.close()

    if not full_text.strip():
        logger.warning("  No text extracted from PDF")
        return []

    filename = os.path.basename(pdf_path)
    inferred_code = _infer_course_code(pdf_path)
    course_hint = f" (filename suggests course: {inferred_code})" if inferred_code else ""

    prompt = (
        f'You are analyzing a course syllabus/schedule from the file "{filename}"{course_hint}.\n\n'
        "Extract EVERY graded item from this document using the extract_graded_items tool.\n\n"
        "### What to look for:\n"
        "- Assignments, homework, problem sets\n"
        "- Quizzes, exams, midterms, finals\n"
        "- Labs, lab reports, lab practicals\n"
        "- Projects, papers, essays\n"
        "- Discussion board posts, discussion responses, weekly discussions\n"
        "- Participation, attendance, in-class activities\n"
        "- Presentations, group work, peer reviews\n"
        "- Any other graded activity with a due date or scheduled date\n\n"
        "### Rules:\n"
        "- Include EVERY graded item — do not skip any, even if they seem minor.\n"
        "- If a discussion has multiple posts due on different dates, list each separately.\n"
        "- If an item has no specific due date but a week or month, use the 15th of that month.\n"
        '- Due dates must be in MM/DD format like "1/28" or "2/4". Use \'TBD\' if unknown.\n'
        "- Set the course_code to the course number found in the syllabus header (e.g. 'CMSC331', 'MATH141').\n\n"
        f"### Text:\n{full_text}"
    )

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        tools=[EXTRACT_TOOL],  # type: ignore[list-item]
        temperature=0.2,
    )

    choice = response.choices[0]
    if not choice.message.tool_calls:
        logger.warning("  LLM did not call extract_graded_items, trying content fallback")
        return _fallback_parse(choice.message.content, inferred_code)

    args = choice.message.tool_calls[0].function.arguments  # type: ignore[union-attr]
    parsed = json.loads(args)

    course_code = parsed.get("course_code", inferred_code)
    items = []
    for item in parsed.get("items", []):
        if not item.get("course_code"):
            item["course_code"] = course_code
        items.append(GradedItem(**item))
    return items


def _fallback_parse(content: str | None, inferred_code: str = "") -> list[GradedItem]:
    if not content:
        return []
    items = []
    try:
        parsed = json.loads(content)
        if isinstance(parsed, list):
            for item in parsed:
                if not item.get("course_code"):
                    item["course_code"] = inferred_code
                items.append(GradedItem(**item))
        elif isinstance(parsed, dict) and "items" in parsed:
            course_code = parsed.get("course_code", inferred_code)
            for item in parsed["items"]:
                if not item.get("course_code"):
                    item["course_code"] = course_code
                items.append(GradedItem(**item))
    except (json.JSONDecodeError, Exception):
        logger.warning("  Fallback JSON parsing also failed")
    return items


def classify_item_type(item_type: str) -> str:
    lower = item_type.lower()
    if lower in ("quiz", "exam", "test", "midterm", "final", "lab practical"):
        return "fixed"
    if lower in (
        "assignment",
        "homework",
        "project",
        "essay",
        "paper",
        "discussion",
        "lab report",
        "participation",
        "presentation",
        "lab",
    ):
        return "due_date"
    return "due_date"

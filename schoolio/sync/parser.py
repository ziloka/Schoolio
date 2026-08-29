from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
import os
import re

import fitz
from openai import AsyncOpenAI

from schoolio.schedule_detection import (
    EXTRACT_TOOL,
    GradedItem,
    extract_schedule_text,
    find_schedule_pages,
)
from schoolio.sync.config import SyncConfig

logger = logging.getLogger("schoolio.sync.parser")

_COURSE_CODE_PATTERNS = [
    re.compile(r"(?<![A-Za-z])([A-Z]{2,4}\s*\d{3}[A-Z]?)(?![A-Za-z0-9])", re.IGNORECASE),
    re.compile(r"(?<![A-Za-z])([A-Z]{2,4}\d{3}[A-Z]?)(?![A-Za-z0-9])", re.IGNORECASE),
]


def _infer_course_code(filename: str) -> str:
    stem = os.path.splitext(os.path.basename(filename))[0]
    for p in _COURSE_CODE_PATTERNS:
        m = p.search(stem)
        if m:
            code = m.group(1).upper().replace(" ", "")
            if len(code) >= 5:
                return code
    return ""


def _infer_course_code_from_text(text: str) -> str:
    for p in _COURSE_CODE_PATTERNS:
        m = p.search(text[:500])
        if m:
            code = m.group(1).upper().replace(" ", "")
            if len(code) >= 5:
                return code
    return ""


def _csv_to_markdown(text: str) -> str:
    rows = list(csv.reader(io.StringIO(text)))
    if len(rows) < 2:
        return text
    header = rows[0]
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("| " + " | ".join("---" for _ in header) + " |")
    for row in rows[1:]:
        padded = list(row) + [""] * (len(header) - len(row))
        lines.append("| " + " | ".join(padded) + " |")
    return "\n".join(lines)


def _read_file_text(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()

    if ext == ".pdf":
        doc = fitz.open(path)
        schedule_pages = find_schedule_pages(doc)
        if schedule_pages:
            text = extract_schedule_text(doc, schedule_pages)
        else:
            text = ""
            for page in doc:
                text += page.get_text() + "\n"
        doc.close()
        return text.strip()

    elif ext in (".xlsx", ".xls"):
        from openpyxl import load_workbook

        wb = load_workbook(path, read_only=True, data_only=True)
        rows = []
        for sheet in wb.worksheets:
            sheet_rows = []
            for row in sheet.iter_rows(values_only=True):
                cleaned = [str(c) if c is not None else "" for c in row]
                sheet_rows.append(cleaned)
            if sheet_rows:
                if len(wb.worksheets) > 1:
                    rows.append(f"--- Sheet: {sheet.title} ---")
                header = sheet_rows[0]
                rows.append("| " + " | ".join(header) + " |")
                rows.append("| " + " | ".join("---" for _ in header) + " |")
                for data_row in sheet_rows[1:]:
                    padded = list(data_row) + [""] * (len(header) - len(data_row))
                    rows.append("| " + " | ".join(padded) + " |")
        wb.close()
        return "\n".join(rows)

    elif ext == ".docx":
        from docx import Document

        doc = Document(path)
        parts = []
        for para in doc.paragraphs:
            if para.text.strip():
                parts.append(para.text.strip())
        for table in doc.tables:
            table_rows = []
            for row in table.rows:
                table_rows.append([cell.text.strip() for cell in row.cells])
            if table_rows:
                header = table_rows[0]
                parts.append("| " + " | ".join(header) + " |")
                parts.append("| " + " | ".join("---" for _ in header) + " |")
                for data_row in table_rows[1:]:
                    padded = list(data_row) + [""] * (len(header) - len(data_row))
                    parts.append("| " + " | ".join(padded) + " |")
        return "\n".join(parts)

    elif ext == ".csv":
        with open(path, encoding="utf-8-sig") as f:
            raw = f.read()
        return _csv_to_markdown(raw)

    elif ext == ".txt":
        with open(path, encoding="utf-8-sig") as f:
            return f.read().strip()

    else:
        logger.warning("Unsupported file type: %s (%s)", ext, path)
        return ""


def _group_files_by_course(file_paths: list[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for path in file_paths:
        code = _infer_course_code(path)
        if not code:
            text = _read_file_text(path)
            code = _infer_course_code_from_text(text)
        if code:
            groups.setdefault(code, []).append(path)
        else:
            groups.setdefault("__ungrouped__", []).append(path)
    return groups


def _build_group_prompt(
    group_code: str,
    file_paths: list[str],
    file_texts: list[str],
) -> str:
    parts = []
    for fpath, ftext in zip(file_paths, file_texts):
        fname = os.path.basename(fpath)
        parts.append(f"--- FILE: {fname} ---\n{ftext}")
    combined = "\n\n".join(parts)

    code_hint = (
        f" (filenames suggest course: {group_code})"
        if group_code != "__ungrouped__" and group_code
        else ""
    )

    prompt = (
        f'You are analyzing course materials from {len(file_paths)} file(s) for the same course{code_hint}.\n\n'
        "Extract EVERY graded item from ALL of these files using the extract_graded_items tool.\n\n"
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
        "- Include EVERY graded item from ALL files — do not skip any, even if they seem minor.\n"
        "- If a discussion has multiple posts due on different dates, list each separately.\n"
        "- If an item has no specific due date but a week or month, use the 15th of that month.\n"
        '- Due dates must be in MM/DD format like "1/28" or "2/4". Use \'TBD\' if unknown.\n'
        "- Set the course_code to the course number found in the document (e.g. 'CMSC331', 'MATH141').\n\n"
        f"### Text:\n{combined}"
    )
    return prompt


async def _call_llm_extract(
    client: AsyncOpenAI,
    model: str,
    prompt: str,
    inferred_code: str,
) -> list[GradedItem]:
    response = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        tools=[EXTRACT_TOOL],
        temperature=0.2,
    )
    choice = response.choices[0]
    if not choice.message.tool_calls:
        logger.warning("  LLM did not call extract_graded_items, trying content fallback")
        return _fallback_parse(choice.message.content, inferred_code)

    args = choice.message.tool_calls[0].function.arguments
    parsed = json.loads(args)

    course_code = parsed.get("course_code", inferred_code)
    items = []
    for item in parsed.get("items", []):
        if not item.get("course_code"):
            item["course_code"] = course_code
        items.append(GradedItem(**item))
    return items


async def _aggressive_second_pass(
    client: AsyncOpenAI,
    model: str,
    original_prompt: str,
    original_items: list[GradedItem],
) -> list[GradedItem]:
    existing_summary = "\n".join(
        f"  - {item.name} ({item.type}, due {item.due_date})"
        for item in original_items
    )
    second_prompt = (
        f"{original_prompt}\n\n"
        "### Items already extracted:\n"
        f"{existing_summary}\n\n"
        "### SECOND PASS INSTRUCTION:\n"
        "Review the text again carefully. What graded items were missed in the first pass?\n"
        "Focus on item types or entries that might have been overlooked — e.g., if only homework was extracted\n"
        "but quizzes, exams, or projects also exist, extract those now.\n"
        "Return ONLY the items that were NOT in the first extraction — do NOT return duplicates.\n"
        "If nothing was missed, return an empty items list."
    )
    new_items = await _call_llm_extract(client, model, second_prompt, "")
    return new_items


async def parse_syllabi(
    file_paths: list[str],
    config: SyncConfig,
    aggressive: bool = False,
    max_workers: int = 4,
) -> list[GradedItem]:
    client = AsyncOpenAI(base_url=config.llm_base_url, api_key=config.llm_api_key)
    all_items: list[GradedItem] = []

    groups = _group_files_by_course(file_paths)
    logger.info("Grouped %d file(s) into %d course group(s)", len(file_paths), len(groups))

    sem = asyncio.Semaphore(max_workers)

    async def process_group(group_code: str, grouped_paths: list[str]) -> list[GradedItem]:
        async with sem:
            label = group_code if group_code != "__ungrouped__" else "ungrouped"
            logger.info("Processing group: %s (%d file(s))", label, len(grouped_paths))

            file_texts = []
            for path in grouped_paths:
                text = _read_file_text(path)
                if text.strip():
                    file_texts.append(text)
                else:
                    logger.warning("  No text extracted from %s, skipping", os.path.basename(path))

            if not file_texts:
                logger.warning("  No usable text in group %s", label)
                return []

            inferred_code = (
                group_code
                if group_code != "__ungrouped__"
                else _infer_course_code_from_text(file_texts[0])
            )

            prompt = _build_group_prompt(group_code, grouped_paths, file_texts)
            try:
                items = await _call_llm_extract(client, config.llm_model, prompt, inferred_code)
                logger.info("  Extracted %d item(s) from group %s", len(items), label)

                if aggressive and items:
                    extra = await _aggressive_second_pass(client, config.llm_model, prompt, items)
                    if extra:
                        logger.info("  Second pass found %d additional item(s)", len(extra))
                        items.extend(extra)

                if not items:
                    logger.warning("  No graded items found for group %s — LLM may have missed them", label)
                return items
            except Exception as e:
                logger.warning("  Failed to parse group %s: %s", label, e)
                return []

    results = await asyncio.gather(
        *[process_group(code, paths) for code, paths in groups.items()],
        return_exceptions=False,
    )
    for result in results:
        all_items.extend(result)

    return all_items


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
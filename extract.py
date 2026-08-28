from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from typing import Any

import fitz  # pymupdf
from dotenv import load_dotenv
from openai import OpenAI

from schoolio.schedule_detection import (
    EXTRACT_TOOL,
    GradedItem,
    extract_schedule_text,
    find_schedule_pages,
    save_debug_pages,
)
from schoolio.sync.parser import _read_file_text as read_file_text

load_dotenv()

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"

logger = logging.getLogger("syllabus_extract")


def setup_debug_logging(out_dir: str) -> None:
    handler = logging.FileHandler(os.path.join(out_dir, "debug.log"), mode="w")
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)s [%(file)s] %(message)s",
            defaults={"file": "global"},
        )
    )
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)


def file_logger(file_path: str) -> logging.LoggerAdapter:
    basename = os.path.splitext(os.path.basename(file_path))[0]
    return logging.LoggerAdapter(logger, {"file": basename})


def _get_pdf_metadata(
    pdf_file: str,
    debug: bool,
    out_dir: str,
) -> tuple[int, list[int], str]:
    doc = fitz.open(pdf_file)
    schedule_pages = find_schedule_pages(doc)
    page_nums = [p["page_no"] + 1 for p in schedule_pages]
    total_pages = len(doc)

    if debug:
        save_debug_pages(doc, schedule_pages, pdf_file, output_dir=out_dir)

    if schedule_pages:
        text = extract_schedule_text(doc, schedule_pages)
    else:
        text = ""
        for page in doc:
            text += page.get_text() + "\n"

    doc.close()
    return total_pages, page_nums, text.strip()


def process_one_file(
    file_path: str,
    client: OpenAI,
    model: str,
    debug: bool,
    out_dir: str,
) -> tuple[str, int, list[int], list[GradedItem] | None, str | None]:
    log = file_logger(file_path)
    t_start = time.perf_counter()
    log.info("Processing")

    t_parse = time.perf_counter()
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        total_pages, page_nums, file_text = _get_pdf_metadata(file_path, debug, out_dir)
    else:
        total_pages, page_nums = 0, []
        file_text = read_file_text(file_path)
        log.info("Schedule pages: N/A (non-PDF)")

    t_parse_done = time.perf_counter()
    log.info("Timing: parse=%.3fs", t_parse_done - t_parse)

    if not file_text:
        log.warning("No text extracted from file")
        return file_path, total_pages, page_nums, None, "no text found"

    filename = os.path.basename(file_path)
    prompt = (
        f'You are analyzing a course syllabus/schedule from the file "{filename}".\n\n'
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
        f"### Text:\n{file_text}"
    )

    t_llm = time.perf_counter()
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            tools=[EXTRACT_TOOL],
            temperature=0.3,
        )
        choice = response.choices[0]
        if not choice.message.tool_calls:
            raise ValueError("Model did not call extract_graded_items")
        args = choice.message.tool_calls[0].function.arguments
        parsed = json.loads(args)
        course_code = parsed.get("course_code", "")
        result = []
        for item in parsed.get("items", []):
            if not item.get("course_code"):
                item["course_code"] = course_code
            result.append(GradedItem(**item))
        t_llm_done = time.perf_counter()
        log.info(
            "Timing: parse=%.3fs llm_call=%.3fs total=%.3fs",
            t_parse_done - t_parse,
            t_llm_done - t_llm,
            t_llm_done - t_start,
        )
        return file_path, total_pages, page_nums, result, None
    except Exception as e:
        t_llm_done = time.perf_counter()
        log.error("LLM call failed: %s", e)
        log.info(
            "Timing: parse=%.3fs llm_call=%.3fs total=%.3fs",
            t_parse_done - t_parse,
            t_llm_done - t_llm,
            t_llm_done - t_start,
        )
        return file_path, total_pages, page_nums, None, str(e)


def process_one_file_local(
    file_path: str,
    extractor: Any,
    debug: bool,
    out_dir: str,
) -> tuple[str, int, list[int], list[GradedItem] | None, str | None]:
    """Extract using the local TinyGrad model (no LLM API call, fully offline)."""
    log = file_logger(file_path)
    t_start = time.perf_counter()

    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        total_pages, page_nums, file_text = _get_pdf_metadata(file_path, debug, out_dir)
    else:
        total_pages, page_nums = 0, []
        file_text = read_file_text(file_path)

    if not file_text:
        log.warning("No text extracted from file")
        return file_path, total_pages, page_nums, None, "no text found"

    t_model = time.perf_counter()
    try:
        result = extractor.extract(file_text)
    except Exception as e:
        return file_path, total_pages, page_nums, None, f"local model failed: {e}"
    t_done = time.perf_counter()

    log.info(
        "Local extraction: text=%.3fs model=%.3fs total=%.3fs (%d items)",
        t_model - t_start,
        t_done - t_model,
        t_done - t_start,
        len(result),
    )
    return file_path, total_pages, page_nums, result, None


def _find_files(input_dir: str) -> list[str]:
    supported_extensions = (".pdf", ".xlsx", ".xls", ".docx", ".txt", ".csv")
    files = []
    for f in os.listdir(input_dir):
        if any(f.lower().endswith(ext) for ext in supported_extensions):
            files.append(os.path.join(input_dir, f))
    files.sort()
    return files


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract graded items from course syllabus/schedule files (PDF, XLSX, DOCX, TXT, CSV)."
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("LLM_MODEL", "google/gemini-2.5-flash"),
        help="Model name (default: $LLM_MODEL or google/gemini-2.5-flash)",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL),
        help=f"OpenAI-compatible API base URL (default: $LLM_BASE_URL or {DEFAULT_BASE_URL})",
    )
    parser.add_argument("--api-key", default=os.environ.get("LLM_API_KEY", ""), help="API key (default: $LLM_API_KEY)")
    parser.add_argument("--local", action="store_true", help="Use the local TinyGrad model instead of an API-based LLM")
    parser.add_argument(
        "--debug", action="store_true", help="Save annotated debug images and log to the output directory"
    )
    parser.add_argument(
        "--profile", action="store_true", help="Run with cProfile and save results to out-dir/profile.prof"
    )
    parser.add_argument(
        "--out-dir", default="./out", help="Output directory for JSON results, debug images, and logs (default: ./out)"
    )
    parser.add_argument(
        "file", nargs="?", default=None, help="Path to a single file (default: process all files in input_pdfs/)"
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.debug:
        setup_debug_logging(args.out_dir)

    if args.local:
        try:
            from schoolio.local_extractor import LocalExtractor

            model_path = LocalExtractor.default_model_path()
            if not os.path.exists(model_path):
                print(f"ERROR: Local model weights not found at {model_path}")
                print("  Train the model first: python scripts/train_local_extractor.py")
                sys.exit(1)
            extractor = LocalExtractor()
            extractor.load(model_path)
            print(f"Using local model (threshold={extractor.threshold})")
        except ImportError as e:
            print(f"ERROR: Could not import LocalExtractor: {e}")
            print("  Install dependencies: pip install tinygrad tiktoken numpy")
            sys.exit(1)
    else:
        if not args.api_key:
            print("ERROR: LLM_API_KEY is not set. Add it to your .env file or pass --api-key.", file=sys.stderr)
            sys.exit(1)
        client = OpenAI(base_url=args.base_url, api_key=args.api_key)

    if args.file:
        file_paths = [args.file]
    else:
        input_dir = "./input_pdfs"
        file_paths = _find_files(input_dir)
        if not file_paths:
            print(f"No supported files found in {input_dir}")
            return

    print(f"Processing {len(file_paths)} file(s)...")

    for file_path in file_paths:
        if args.local:
            file_path, total_pages, page_nums, result, error = process_one_file_local(
                file_path, extractor, args.debug, args.out_dir
            )
        else:
            file_path, total_pages, page_nums, result, error = process_one_file(
                file_path,
                client,
                args.model,
                args.debug,
                args.out_dir,
            )

        print(f"\n{file_path}")
        if total_pages > 0:
            print(f"  {total_pages} pages total, schedule pages: {page_nums}")
        else:
            print("  (non-PDF file)")

        if error:
            print(f"  Error: {error}")
            continue

        assert result is not None

        basename = os.path.splitext(os.path.basename(file_path))[0]
        out_path = os.path.join(args.out_dir, f"{basename}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump([item.model_dump() for item in result], f, indent=2)
        print(f"  -> {out_path} ({len(result)} items)")

    print("\nDone.")


if __name__ == "__main__":
    import sys as _sys

    if "--profile" in _sys.argv:
        import cProfile
        import pstats

        _sys.argv.remove("--profile")
        profiler = cProfile.Profile()
        profiler.enable()
        main()
        profiler.disable()
        out_dir = "./out"
        for i, arg in enumerate(_sys.argv):
            if arg == "--out-dir" and i + 1 < len(_sys.argv):
                out_dir = _sys.argv[i + 1]
        prof_path = os.path.join(out_dir, "profile.prof")
        profiler.dump_stats(prof_path)
        print(f"\nProfile saved to {prof_path}")
        print("\nTop 20 by cumulative time:")
        stats = pstats.Stats(profiler)
        stats.sort_stats("cumulative")
        stats.print_stats(20)
    else:
        main()

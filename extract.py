import argparse
import json
import logging
import os
import sys
import time
import traceback
from typing import List

import fitz  # pymupdf
from openai import OpenAI

from schedule_detection import (
    find_schedule_pages, extract_schedule_text, save_debug_pages,
    GradedItem, ExtractionResult,
)

DEFAULT_BASE_URL = "http://host.docker.internal:11434/v1"

logger = logging.getLogger("syllabus_extract")


def setup_debug_logging(out_dir):
    handler = logging.FileHandler(os.path.join(out_dir, "debug.log"), mode="w")
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)s [%(pdf)s] %(message)s",
        defaults={"pdf": "global"},
    ))
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)


def pdf_logger(pdf_file):
    """Return a LoggerAdapter that prefixes log messages with the PDF basename."""
    basename = os.path.splitext(os.path.basename(pdf_file))[0]
    return logging.LoggerAdapter(logger, {"pdf": basename})


def strip_markdown_fences(text):
    """Strip ```json ... ``` wrappers from model output."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("\n", 1)[1] if "\n" in stripped else stripped[3:]
        if stripped.rstrip().endswith("```"):
            stripped = stripped.rstrip()[:-3].rstrip()
        logger.debug("Stripped markdown fences from response")
        return stripped
    return text


def parse_result(result, pdf_file):
    """Validate LLM output against pydantic model. Returns ExtractionResult or None."""
    log = pdf_logger(pdf_file)
    result = strip_markdown_fences(result)
    try:
        validated = ExtractionResult.model_validate_json(result)
        return validated
    except Exception:
        pass
    try:
        parsed = json.loads(result)
        if isinstance(parsed, list):
            return ExtractionResult(items=[GradedItem.model_validate(i) for i in parsed])
    except Exception:
        pass
    print(f"  Validation error for {pdf_file}")
    print(f"  Raw output: {result}")
    log.error("Validation error\nRaw: %s", result)
    return None


def process_one_pdf(pdf_file, client, model, debug, out_dir):
    """Process a single PDF: parse, extract schedule, call LLM, write result."""
    log = pdf_logger(pdf_file)
    t_start = time.perf_counter()
    log.info("Processing")

    # --- PDF parsing ---
    t_pdf = time.perf_counter()
    doc = fitz.open(pdf_file)

    schedule_pages = find_schedule_pages(doc)
    page_nums = [p["page_no"] + 1 for p in schedule_pages]
    total_pages = len(doc)
    log.info("Schedule pages: %s", page_nums)
    for p in schedule_pages:
        log.debug("  page %d: %s", p["page_no"] + 1, p)

    if debug:
        save_debug_pages(doc, schedule_pages, pdf_file, output_dir=out_dir)

    if not schedule_pages:
        log.warning("No schedule pages found")
        doc.close()
        log.info("Timing: pdf=%.3fs total=%.3fs (no schedule)", time.perf_counter() - t_pdf, time.perf_counter() - t_start)
        return pdf_file, total_pages, page_nums, None, "no schedule pages"

    schedule_text = extract_schedule_text(doc, schedule_pages)
    doc.close()
    t_pdf_done = time.perf_counter()
    log.info("Timing: pdf_parse=%.3fs", t_pdf_done - t_pdf)

    # --- LLM call ---
    messages = [{
        "role": "user",
        "content": (
            "Extract every graded item from this course schedule.\n\n"
            "Return a JSON object with an \"items\" array. Each item has exactly 3 fields:\n"
            '  {"items": [{"name": "...", "due_date": "MM/DD", "type": "..."}]}\n\n'
            "Rules:\n"
            '- "type" must be one of: assignment, quiz, exam, lab, project, homework\n'
            '- "due_date" must be MM/DD format like "1/28" or "2/4"\n'
            "- Include every graded item from every week. Do not skip any.\n"
            "- Return ONLY valid JSON, no other text.\n\n"
            f"{schedule_text}"
        )
    }]
    base_kwargs = dict(model=model, messages=messages, temperature=0, top_p=0)

    t_llm = time.perf_counter()
    for response_format in [
        {"type": "json_schema", "json_schema": {"name": "extraction_result", "schema": ExtractionResult.model_json_schema()}},
        {"type": "json_object"},
        None,
    ]:
        try:
            kwargs = {**base_kwargs}
            if response_format:
                kwargs["response_format"] = response_format
            response = client.chat.completions.create(**kwargs)
            t_llm_done = time.perf_counter()
            result = response.choices[0].message.content
            log.info("Timing: pdf_parse=%.3fs llm_call=%.3fs total=%.3fs",
                      t_pdf_done - t_pdf, t_llm_done - t_llm, t_llm_done - t_start)
            return pdf_file, total_pages, page_nums, result, None
        except Exception as e:
            log.debug("response_format %s failed: %s", response_format, e)
            continue

    t_llm_done = time.perf_counter()
    log.error("All response_format attempts failed")
    log.info("Timing: pdf_parse=%.3fs llm_attempts=%.3fs total=%.3fs",
              t_pdf_done - t_pdf, t_llm_done - t_llm, t_llm_done - t_start)
    return pdf_file, total_pages, page_nums, None, "all response formats failed"


def main():
    parser = argparse.ArgumentParser(
        description="Extract graded items from course schedule PDFs."
    )
    parser.add_argument(
        "--model", default="granite4:350m",
        help="Model name (default: granite4:350m)"
    )
    parser.add_argument(
        "--base-url", default=DEFAULT_BASE_URL,
        help=f"OpenAI-compatible API base URL (default: {DEFAULT_BASE_URL})"
    )
    parser.add_argument(
        "--api-key", default="ollama",
        help="API key (default: ollama)"
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Save annotated debug images and log to the output directory"
    )
    parser.add_argument(
        "--profile", action="store_true",
        help="Run with cProfile and save results to out-dir/profile.prof"
    )
    parser.add_argument(
        "--out-dir", default="./out",
        help="Output directory for JSON results, debug images, and logs (default: ./out)"
    )
    parser.add_argument(
        "pdf", nargs="?", default=None,
        help="Path to a single PDF (default: process all PDFs in input_pdfs/)"
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.debug:
        setup_debug_logging(args.out_dir)

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)

    if args.pdf:
        pdf_files = [args.pdf]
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

    print(f"Processing {len(pdf_files)} PDFs...")

    for pdf_file in pdf_files:
        pdf_file, total_pages, page_nums, result, error = process_one_pdf(
            pdf_file, client, args.model, args.debug, args.out_dir
        )

        print(f"\n{pdf_file}")
        print(f"  {total_pages} pages total, schedule pages: {page_nums}")

        if error:
            print(f"  Error: {error}")
            continue

        validated = parse_result(result, pdf_file)
        if validated:
            basename = os.path.splitext(os.path.basename(pdf_file))[0]
            out_path = os.path.join(args.out_dir, f"{basename}.json")
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(validated.model_dump_json(indent=2))
            print(f"  -> {out_path} ({len(validated.items)} items)")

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

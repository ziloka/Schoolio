import argparse
import json
import logging
import os
import time

from dotenv import load_dotenv
import fitz  # pymupdf
import ollama

load_dotenv()

from schoolio.schedule_detection import (
    find_schedule_pages, extract_schedule_text, save_debug_pages,
    GradedItem, EXTRACT_TOOL,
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
    basename = os.path.splitext(os.path.basename(pdf_file))[0]
    return logging.LoggerAdapter(logger, {"pdf": basename})


def process_one_pdf(pdf_file, client, model, debug, out_dir):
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

    # --- LLM call via ollama (function calling) ---
    prompt = (
        "Extract every graded item from this course schedule using the extract_graded_items tool. "
        "Include every graded item from every week — do not skip any. "
        "Due dates must be in MM/DD format like \"1/28\" or \"2/4\".\n\n"
        f"### Text:\n{schedule_text}"
    )

    t_llm = time.perf_counter()
    try:
        response = client.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            tools=[EXTRACT_TOOL],
            options={"temperature": 0.3},
        )
        tool_calls = response.message.tool_calls or []
        if not tool_calls:
            raise ValueError("Model did not call extract_graded_items")
        args = tool_calls[0].function.arguments
        result = [GradedItem(**item) for item in args.get("items", [])]
        t_llm_done = time.perf_counter()
        log.info("Timing: pdf_parse=%.3fs llm_call=%.3fs total=%.3fs",
                  t_pdf_done - t_pdf, t_llm_done - t_llm, t_llm_done - t_start)
        return pdf_file, total_pages, page_nums, result, None
    except Exception as e:
        t_llm_done = time.perf_counter()
        log.error("LLM call failed: %s", e)
        log.info("Timing: pdf_parse=%.3fs llm_call=%.3fs total=%.3fs",
                  t_pdf_done - t_pdf, t_llm_done - t_llm, t_llm_done - t_start)
        return pdf_file, total_pages, page_nums, None, str(e)


def main():
    parser = argparse.ArgumentParser(
        description="Extract graded items from course schedule PDFs."
    )
    parser.add_argument(
        "--model", default=os.environ.get("LLM_MODEL", "granite4:350m"),
        help="Model name (default: $LLM_MODEL or granite4:350m)"
    )
    parser.add_argument(
        "--base-url", default=os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL),
        help=f"Ollama host URL (default: $LLM_BASE_URL or {DEFAULT_BASE_URL})"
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

    client = ollama.Client(host=args.base_url)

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
            pdf_file, client, args.model, args.debug, args.out_dir,
        )

        print(f"\n{pdf_file}")
        print(f"  {total_pages} pages total, schedule pages: {page_nums}")

        if error:
            print(f"  Error: {error}")
            continue

        basename = os.path.splitext(os.path.basename(pdf_file))[0]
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

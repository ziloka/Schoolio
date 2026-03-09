import argparse
import json
import os
import sys

import fitz  # pymupdf
from openai import OpenAI

from schedule_detection import find_schedule_pages, extract_schedule_text

DEFAULT_BASE_URL = "http://host.docker.internal:11434/v1"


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
        "pdf", nargs="?", default=None,
        help="Path to a single PDF (default: process all PDFs in input_pdfs/)"
    )
    args = parser.parse_args()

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
        print(f"  Sending {len(schedule_text)} chars to {args.model}...")
        try:
            response = client.chat.completions.create(
                model=args.model,
                messages=[{
                    "role": "user",
                    "content": (
                        "Extract every graded item from this course schedule.\n\n"
                        "Return a JSON array of objects. Each object has exactly 3 fields:\n"
                        '  {"name": "...", "due_date": "MM/DD", "type": "..."}\n\n'
                        "Rules:\n"
                        '- "type" must be one of: assignment, quiz, exam, lab, project, homework\n'
                        '- "due_date" must be MM/DD format like "1/28" or "2/4"\n'
                        "- Include every graded item from every week. Do not skip any.\n\n"
                        f"{schedule_text}"
                    )
                }],
                temperature=0,
                top_p=0,
                response_format={"type": "json_object"},
            )
            print(response.choices[0].message.content)
        except Exception as e:
            print(f"  Error: {e}")

    print("\nDone.")


if __name__ == "__main__":
    main()

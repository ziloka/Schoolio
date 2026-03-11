"""Generate fine-tuning training data using a large model as the teacher.

Runs the text-based extraction pipeline against every PDF in input_pdfs/,
using a large model (e.g. llama-3.3-70b on Groq) to produce high-quality
JSON output. Saves each example as a chat-format JSONL row suitable for
fine-tuning smaller models.

Usage:
    # Using Groq (recommended for speed + quality)
    python finetuning/generate_training_data.py \
        --base-url https://api.groq.com/openai/v1 \
        --api-key gsk_... \
        --model llama-3.3-70b-versatile

    # Using local Ollama with a large model
    python finetuning/generate_training_data.py \
        --base-url http://localhost:11434/v1 \
        --model qwen3:32b

Output is written to finetuning/training_data.jsonl
"""

import argparse
import json
import os
import sys
from typing import List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import instructor
from dotenv import load_dotenv
import fitz
from openai import OpenAI

load_dotenv()

from schedule_detection import find_schedule_pages, extract_schedule_text, GradedItem

TEMPLATE = json.dumps([{
    "name": "",
    "due_date": "",
    "type": "",
}], indent=4)

USER_PROMPT_TEMPLATE = (
    f"### Template:\n{TEMPLATE}\n\n"
    "### Text:\n{schedule_text}"
)


def main():
    parser = argparse.ArgumentParser(
        description="Generate fine-tuning data using a large teacher model."
    )
    parser.add_argument(
        "--model", default=os.environ.get("LLM_MODEL"),
        required="LLM_MODEL" not in os.environ,
        help="Teacher model name (default: $LLM_MODEL)"
    )
    parser.add_argument(
        "--base-url", default=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"),
        help="OpenAI-compatible API base URL (default: $LLM_BASE_URL or http://localhost:11434/v1)"
    )
    parser.add_argument(
        "--api-key", default=os.environ.get("LLM_API_KEY", "ollama"),
        help="API key (default: $LLM_API_KEY or ollama)"
    )
    parser.add_argument(
        "--output", default=os.path.join(os.path.dirname(__file__), "training_data.jsonl"),
        help="Output JSONL file (default: finetuning/training_data.jsonl)"
    )
    parser.add_argument(
        "--input-dir", default="../input_pdfs",
        help="Directory containing input PDFs"
    )
    args = parser.parse_args()

    client = instructor.from_openai(OpenAI(base_url=args.base_url, api_key=args.api_key), mode=instructor.Mode.JSON)

    pdf_files = [
        os.path.join(args.input_dir, f)
        for f in os.listdir(args.input_dir)
        if f.lower().endswith(".pdf")
    ]

    if not pdf_files:
        print(f"No PDFs found in {args.input_dir}")
        return

    print(f"Found {len(pdf_files)} PDFs")
    examples = []

    for pdf_file in pdf_files:
        print(f"\nProcessing {pdf_file}...")
        doc = fitz.open(pdf_file)
        schedule_pages = find_schedule_pages(doc)

        if not schedule_pages:
            print("  No schedule pages found, skipping.")
            doc.close()
            continue

        schedule_text = extract_schedule_text(doc, schedule_pages)
        doc.close()

        page_nums = [p["page_no"] + 1 for p in schedule_pages]
        print(f"  Schedule pages: {page_nums}, {len(schedule_text)} chars")

        user_content = USER_PROMPT_TEMPLATE.format(schedule_text=schedule_text)

        print(f"  Querying {args.model}...")
        try:
            items = client.chat.completions.create(
                model=args.model,
                messages=[
                    {"role": "user", "content": user_content},
                ],
                response_model=List[GradedItem],
                temperature=0,
            )
            assistant_content = json.dumps([item.model_dump() for item in items], ensure_ascii=False)
            print(f"  Got {len(items)} items")

            example = {
                "messages": [
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": assistant_content},
                ],
                "source_pdf": os.path.basename(pdf_file),
            }
            examples.append(example)

        except Exception as e:
            print(f"  Error: {e}")

    # Write JSONL
    with open(args.output, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"\nWrote {len(examples)} examples to {args.output}")


if __name__ == "__main__":
    main()

"""Generate fine-tuning training data using a large model as the teacher.

Runs the text-based extraction pipeline against every PDF in input_pdfs/,
using a large model (e.g. llama-3.3-70b on Groq) to produce high-quality
JSON output. Saves each example as a chat-format JSONL row suitable for
fine-tuning smaller models.

Usage:
    # Reads LLM_MODEL, LLM_BASE_URL, LLM_API_KEY from finetuning/.env automatically
    python finetuning/generate_training_data.py

    # Override any value via CLI
    python finetuning/generate_training_data.py --model llama-3.3-70b-versatile
    python finetuning/generate_training_data.py --base-url https://api.groq.com/openai/v1 --api-key gsk_...

    # Split output into train/test (80/20)
    python finetuning/generate_training_data.py --test-split 0.2

Output:
    finetuning/training_data.jsonl         (all examples)
    finetuning/training_data_train.jsonl   (if --test-split used)
    finetuning/training_data_test.jsonl    (if --test-split used)
"""

import argparse
import json
import os
import random
import sys
from typing import List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dotenv import load_dotenv
import fitz
from openai import OpenAI
from pydantic import BaseModel

_HERE = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(_HERE, ".env"))           # finetuning/.env (Groq settings)
load_dotenv(os.path.join(_HERE, "..", ".env"))     # root .env (fallback)

from schedule_detection import find_schedule_pages, extract_schedule_text, GradedItem


class _Schedule(BaseModel):
    items: List[GradedItem]


SYSTEM_PROMPT = (
    "You are a precise data extractor. Extract every graded item from the provided "
    "course schedule text and return them as a JSON array. Each object must have "
    "exactly 3 fields: name (string), due_date (MM/DD format like \"1/28\"), and "
    "type (one of: assignment, quiz, exam, lab, project, homework). "
    "Do not skip any item. Do not add items that are not in the text."
)

USER_PROMPT_TEMPLATE = "### Schedule Text:\n{schedule_text}"


def query_teacher(client, model: str, schedule_text: str):
    """Query the teacher model. Returns (items, error)."""
    user_content = USER_PROMPT_TEMPLATE.format(schedule_text=schedule_text)
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            response_format={"type": "json_object"},
            temperature=0,
        )
        raw = response.choices[0].message.content
        # Accept both {"items": [...]} and bare [...]
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            items_raw = parsed
        elif "items" in parsed:
            items_raw = parsed["items"]
        else:
            # Single flat object — wrap it
            items_raw = [parsed]
        validated = _Schedule(items=items_raw)
        return [item.model_dump() for item in validated.items], user_content, None
    except Exception as e:
        return None, user_content, str(e)


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} examples → {path}")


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
        help="API key (default: $LLM_API_KEY or 'ollama' for local Ollama)"
    )
    parser.add_argument(
        "--output", default=os.path.join(os.path.dirname(__file__), "training_data.jsonl"),
        help="Output JSONL file (default: finetuning/training_data.jsonl)"
    )
    parser.add_argument(
        "--input-dir", default=os.path.join(os.path.dirname(__file__), "..", "input_pdfs"),
        help="Directory containing input PDFs (default: input_pdfs/)"
    )
    parser.add_argument(
        "--test-split", type=float, default=0.0,
        help="Fraction to reserve as test set, e.g. 0.2 (default: 0, no split)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for train/test split (default: 42)"
    )
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)

    input_dir = os.path.realpath(args.input_dir)
    pdf_files = [
        os.path.join(input_dir, f)
        for f in os.listdir(input_dir)
        if f.lower().endswith(".pdf")
    ]

    if not pdf_files:
        print(f"No PDFs found in {input_dir}")
        return

    print(f"Found {len(pdf_files)} PDFs")
    print(f"Teacher model: {args.model} @ {args.base_url}\n")

    examples = []

    for pdf_file in pdf_files:
        print(f"Processing {pdf_file}...")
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
        print(f"  Querying {args.model}...")

        items, user_content, error = query_teacher(client, args.model, schedule_text)

        if error:
            print(f"  Error: {error}")
            continue

        print(f"  Got {len(items)} items")
        examples.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": json.dumps(items, ensure_ascii=False)},
            ],
            "source_pdf": os.path.basename(pdf_file),
        })

    if not examples:
        print("\nNo examples generated.")
        return

    # Write full output
    write_jsonl(args.output, examples)

    # Optional train/test split
    if args.test_split > 0:
        shuffled = list(examples)
        random.seed(args.seed)
        random.shuffle(shuffled)
        n_test = max(1, int(len(shuffled) * args.test_split))
        test_set = shuffled[:n_test]
        train_set = shuffled[n_test:]
        base = args.output.replace(".jsonl", "")
        write_jsonl(f"{base}_train.jsonl", train_set)
        write_jsonl(f"{base}_test.jsonl", test_set)


if __name__ == "__main__":
    main()

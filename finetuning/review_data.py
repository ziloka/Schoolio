"""Review and manually correct generated training data.

Loads training_data.jsonl and prints each example's assistant response
for review. Mark examples as approved or flag them for correction.

Usage:
    python finetuning/review_data.py
    python finetuning/review_data.py --file finetuning/training_data.jsonl
"""

import argparse
import json
import os


def main():
    parser = argparse.ArgumentParser(description="Review training data.")
    parser.add_argument(
        "--file",
        default=os.path.join(os.path.dirname(__file__), "training_data.jsonl"),
        help="JSONL file to review",
    )
    args = parser.parse_args()

    with open(args.file, "r", encoding="utf-8") as f:
        examples = [json.loads(line) for line in f if line.strip()]

    print(f"Loaded {len(examples)} examples\n")

    approved = []
    flagged = []

    for i, ex in enumerate(examples):
        source = ex.get("source_pdf", "unknown")
        assistant_msg = ex["messages"][-1]["content"]

        print(f"{'='*60}")
        print(f"Example {i+1}/{len(examples)} — {source}")
        print(f"{'='*60}")

        try:
            parsed = json.loads(assistant_msg)
            if isinstance(parsed, list):
                items = parsed
            elif isinstance(parsed, dict) and "items" in parsed:
                items = parsed["items"]
            else:
                items = [parsed]

            for item in items:
                name = item.get("name", "?")
                due = item.get("due_date", "?")
                typ = item.get("type", "?")
                print(f"  {due:>8}  {typ:<12}  {name}")
        except json.JSONDecodeError:
            print(f"  [Invalid JSON]: {assistant_msg[:200]}...")

        print()
        choice = input("  [a]pprove / [f]lag / [s]kip / [q]uit: ").strip().lower()

        if choice == "a":
            approved.append(ex)
        elif choice == "f":
            flagged.append(ex)
        elif choice == "q":
            break

    # Write approved examples
    approved_path = args.file.replace(".jsonl", "_approved.jsonl")
    with open(approved_path, "w", encoding="utf-8") as f:
        for ex in approved:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"\nApproved: {len(approved)} → {approved_path}")
    print(f"Flagged:  {len(flagged)}")


if __name__ == "__main__":
    main()

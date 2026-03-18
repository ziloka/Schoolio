"""Split approved training data into train and test sets.

Usage:
    python finetuning/split_data.py                      # 80/20 split
    python finetuning/split_data.py --test-ratio 0.15    # 85/15 split
    python finetuning/split_data.py --seed 99
"""

import argparse
import json
import os
import random


def main():
    parser = argparse.ArgumentParser(description="Split JSONL into train/test.")
    parser.add_argument(
        "--file",
        default=os.path.join(os.path.dirname(__file__), "training_data_approved.jsonl"),
        help="Approved JSONL to split (default: training_data_approved.jsonl)"
    )
    parser.add_argument("--test-ratio", type=float, default=0.2, help="Test fraction (default: 0.2)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    args = parser.parse_args()

    if not os.path.exists(args.file):
        print(f"File not found: {args.file}")
        print("Run generate_training_data.py and review_data.py first.")
        return

    with open(args.file, "r", encoding="utf-8") as f:
        examples = [json.loads(line) for line in f if line.strip()]

    random.seed(args.seed)
    random.shuffle(examples)

    n_test = max(1, int(len(examples) * args.test_ratio))
    test_set = examples[:n_test]
    train_set = examples[n_test:]

    base = os.path.dirname(args.file)
    train_path = os.path.join(base, "train_data.jsonl")
    test_path = os.path.join(base, "test_data.jsonl")

    def write_jsonl(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    write_jsonl(train_path, train_set)
    write_jsonl(test_path, test_set)

    print(f"Total:  {len(examples)} examples")
    print(f"Train:  {len(train_set)} → {train_path}")
    print(f"Test:   {len(test_set)} → {test_path}")


if __name__ == "__main__":
    main()

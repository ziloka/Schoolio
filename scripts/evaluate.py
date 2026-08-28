"""Evaluate extraction model against a held-out test set.

Loads test examples from JSONL, runs inference via Ollama, and computes
field-level metrics (precision, recall, F1, name similarity).

Usage:
    # Reads LLM_MODEL and LLM_BASE_URL from scripts/.env (or root .env) automatically
    python scripts/evaluate.py

    # Override model via CLI
    python scripts/evaluate.py --model syllabus-extractor
    python scripts/evaluate.py --model granite4:350m --verbose

    # Point at a custom test file
    python scripts/evaluate.py --file scripts/test_data.jsonl

Create a test file by running:
    python scripts/split_data.py
"""

import argparse
import json
import os
import sys  # kept for sys.exit
from difflib import SequenceMatcher

import ollama
from dotenv import load_dotenv

from schoolio.schedule_detection import EXTRACT_TOOL

_HERE = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(_HERE, ".env"))  # scripts/.env
load_dotenv(os.path.join(_HERE, "..", ".env"))  # root .env (fallback)

# ---------------------------------------------------------------------------
# Matching helpers
# ---------------------------------------------------------------------------


def _normalize_date(d: str) -> str:
    """Strip leading zeros: '01/05' → '1/5'."""
    parts = d.strip().replace("-", "/").split("/")
    if len(parts) >= 2:
        try:
            return f"{int(parts[0])}/{int(parts[1])}"
        except ValueError:
            pass
    return d.strip().lower()


def _name_sim(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio()


def _item_key(item: dict) -> tuple:
    """(normalized_date, normalized_type) used as matching key."""
    return (
        _normalize_date(item.get("due_date", "")),
        item.get("type", "").lower().strip(),
    )


def match_items(predicted: list, ground_truth: list):
    """Greedy match predicted items to ground truth by (date, type) key.

    Returns:
        matched:  [(pred_item, gt_item), ...]
        extra:    predicted items with no ground truth counterpart
        missed:   ground truth items that were not predicted
    """
    gt_remaining = list(ground_truth)
    matched = []
    extra = []

    for pred in predicted:
        key = _item_key(pred)
        idx = next((i for i, g in enumerate(gt_remaining) if _item_key(g) == key), None)
        if idx is not None:
            matched.append((pred, gt_remaining.pop(idx)))
        else:
            extra.append(pred)

    return matched, extra, gt_remaining  # gt_remaining = missed


def evaluate_example(predicted: list, ground_truth: list) -> dict:
    matched, extra, missed = match_items(predicted, ground_truth)

    n_pred = len(predicted)
    n_gt = len(ground_truth)
    n_matched = len(matched)

    precision = n_matched / n_pred if n_pred else 0.0
    recall = n_matched / n_gt if n_gt else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    name_sims = [_name_sim(p.get("name", ""), g.get("name", "")) for p, g in matched]
    avg_name_sim = sum(name_sims) / len(name_sims) if name_sims else 0.0
    name_exact = sum(1 for s in name_sims if s >= 0.95) / len(name_sims) if name_sims else 0.0

    return {
        "n_gt": n_gt,
        "n_pred": n_pred,
        "n_matched": n_matched,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "avg_name_sim": avg_name_sim,
        "name_exact_rate": name_exact,
        "missed_names": [g.get("name", "?") for g in missed],
        "extra_names": [p.get("name", "?") for p in extra],
    }


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


def run_inference(client, model: str, user_content: str):
    """Returns (items_list, error_str). items_list is [] on error."""
    try:
        response = client.chat(
            model=model,
            messages=[{"role": "user", "content": user_content}],
            tools=[EXTRACT_TOOL],
            options={"temperature": 0},
        )
        tool_calls = response.message.tool_calls or []
        if not tool_calls:
            return [], "Model did not call extract_graded_items"
        args = tool_calls[0].function.arguments
        return args.get("items", []), None
    except Exception as e:
        return [], str(e)


def parse_gt(gt_msg: dict):
    """Parse ground truth from an assistant message dict.

    Handles both formats:
    - New (tool call): {"role": "assistant", "tool_calls": [{"function": {"name": ..., "arguments": {"items": [...]}}}]}
    - Old (JSON content): {"role": "assistant", "content": "{\"items\": [...]}"}
    """
    if gt_msg.get("tool_calls"):
        args = gt_msg["tool_calls"][0]["function"]["arguments"]
        if isinstance(args, str):
            args = json.loads(args)
        return args.get("items", [])
    content = gt_msg.get("content", "")
    raw = json.loads(content)
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict) and "items" in raw:
        return raw["items"]
    return [raw]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Evaluate extraction model on a test set.")
    parser.add_argument(
        "--model",
        default=os.environ.get("LLM_MODEL", "granite4:350m"),
        help="Ollama model name (default: $LLM_MODEL or granite4:350m)",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("LLM_BASE_URL", "http://localhost:11434"),
        help="Ollama host URL (default: $LLM_BASE_URL or http://localhost:11434)",
    )
    parser.add_argument(
        "--file",
        default=os.path.join(os.path.dirname(__file__), "test_data.jsonl"),
        help="Test JSONL file (default: scripts/test_data.jsonl)",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Print per-example details including missed/extra items"
    )
    parser.add_argument("--output", default=None, help="Write per-example results to a JSON file")
    args = parser.parse_args()

    if not os.path.exists(args.file):
        print(f"Test file not found: {args.file}")
        print("Create one with: python scripts/split_data.py")
        sys.exit(1)

    with open(args.file, encoding="utf-8") as f:
        examples = [json.loads(line) for line in f if line.strip()]

    print(f"Test examples: {len(examples)}")
    print(f"Model:         {args.model} @ {args.base_url}\n")

    client = ollama.Client(host=args.base_url)
    all_results = []
    inference_errors = 0

    for i, ex in enumerate(examples):
        source = ex.get("source_pdf", f"ex_{i + 1}")
        user_content = ex["messages"][0]["content"]
        gt_msg = ex["messages"][1]

        try:
            gt_items = parse_gt(gt_msg)
        except (json.JSONDecodeError, KeyError, IndexError):
            print(f"  [{source}] Bad ground truth, skipping")
            continue

        pred_items, error = run_inference(client, args.model, user_content)

        if error:
            inference_errors += 1
            row = {
                "source": source,
                "n_gt": len(gt_items),
                "n_pred": 0,
                "n_matched": 0,
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "avg_name_sim": 0.0,
                "name_exact_rate": 0.0,
                "error": error,
            }
        else:
            row = evaluate_example(pred_items, gt_items)
            row["source"] = source

        all_results.append(row)

        if args.verbose:
            tag = "ERROR" if error else f"P={row['precision']:.2f} R={row['recall']:.2f} F1={row['f1']:.2f}"
            print(f"[{source}]  GT:{row['n_gt']}  Pred:{row['n_pred']}  Matched:{row['n_matched']}  {tag}")
            if not error:
                print(f"  NameSim={row['avg_name_sim']:.2f}  NameExact={row['name_exact_rate']:.2f}")
                if row.get("missed_names"):
                    print(f"  Missed: {row['missed_names'][:5]}")
                if row.get("extra_names"):
                    print(f"  Extra:  {row['extra_names'][:5]}")
            print()

    if not all_results:
        print("No results.")
        return

    n = len(all_results)

    def avg(k: str) -> float:
        return sum(r.get(k, 0) for r in all_results) / n

    total_gt = sum(r.get("n_gt", 0) for r in all_results)
    total_pred = sum(r.get("n_pred", 0) for r in all_results)
    total_matched = sum(r.get("n_matched", 0) for r in all_results)

    print("=" * 52)
    print(f"RESULTS — {n} examples, {inference_errors} inference errors")
    print("=" * 52)
    print(f"  Inference success:  {(n - inference_errors) / n:.1%}")
    print()
    print("  Per-example averages:")
    print(f"    Recall:           {avg('recall'):.3f}")
    print(f"    Precision:        {avg('precision'):.3f}")
    print(f"    F1:               {avg('f1'):.3f}")
    print(f"    Name similarity:  {avg('avg_name_sim'):.3f}")
    print(f"    Name exact (≥95%){avg('name_exact_rate'):.3f}")
    print()
    print("  Corpus totals:")
    print(f"    GT items:         {total_gt}")
    print(f"    Predicted items:  {total_pred}")
    print(f"    Matched:          {total_matched}")
    if total_gt:
        print(f"    Corpus recall:    {total_matched / total_gt:.3f}")
    if total_pred:
        print(f"    Corpus precision: {total_matched / total_pred:.3f}")

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        print(f"\nPer-example results written to {args.output}")


if __name__ == "__main__":
    main()

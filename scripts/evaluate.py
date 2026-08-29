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
import sys

import ollama
from dotenv import load_dotenv

from schoolio.models import EvalResult, InferenceResult, evaluate_example
from schoolio.schedule_detection import EXTRACT_TOOL, ExtractionResult, GradedItem

_HERE = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(_HERE, ".env"))  # scripts/.env
load_dotenv(os.path.join(_HERE, "..", ".env"))  # root .env (fallback)

# ---------------------------------------------------------------------------
# Matching helpers
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


def run_inference(client: ollama.Client, model: str, user_content: str) -> InferenceResult:
    """Returns InferenceResult with items and optional error."""
    try:
        response = client.chat(
            model=model,
            messages=[{"role": "user", "content": user_content}],
            tools=[EXTRACT_TOOL],
            options={"temperature": 0},
        )
        tool_calls = response.message.tool_calls or []
        if not tool_calls:
            return InferenceResult(items=[], error="Model did not call extract_graded_items")
        args = tool_calls[0].function.arguments
        return InferenceResult(items=ExtractionResult.model_validate(args).items)
    except Exception as e:
        return InferenceResult(items=[], error=str(e))


def parse_gt(gt_msg: dict) -> list[GradedItem]:
    """Parse ground truth from an assistant message dict.

    Handles both formats:
    - New (tool call): {"role": "assistant", "tool_calls": [{"function": {"name": ..., "arguments": {"items": [...]}}}]}
    - Old (JSON content): {"role": "assistant", "content": "{\"items\": [...]}"}
    """
    if gt_msg.get("tool_calls"):
        args = gt_msg["tool_calls"][0]["function"]["arguments"]
        if isinstance(args, str):
            args = json.loads(args)
        return ExtractionResult.model_validate(args).items
    content = gt_msg.get("content", "")
    raw = json.loads(content)
    if isinstance(raw, list):
        return [GradedItem(**item) for item in raw]
    if isinstance(raw, dict) and "items" in raw:
        return ExtractionResult.model_validate(raw).items
    return [GradedItem(**raw)]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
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
    all_results: list[EvalResult] = []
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

        inference = run_inference(client, args.model, user_content)

        if inference.error:
            inference_errors += 1
            row = EvalResult(
                n_gt=len(gt_items),
                n_pred=0,
                n_matched=0,
                precision=0.0,
                recall=0.0,
                f1=0.0,
                avg_name_sim=0.0,
                name_exact_rate=0.0,
                missed_names=[],
                extra_names=[],
            )
        else:
            row = evaluate_example(inference.items, gt_items)

        all_results.append(row)

        if args.verbose:
            tag = "ERROR" if inference.error else f"P={row.precision:.2f} R={row.recall:.2f} F1={row.f1:.2f}"
            print(f"[{source}]  GT:{row.n_gt}  Pred:{row.n_pred}  Matched:{row.n_matched}  {tag}")
            if not inference.error:
                print(f"  NameSim={row.avg_name_sim:.2f}  NameExact={row.name_exact_rate:.2f}")
                if row.missed_names:
                    print(f"  Missed: {row.missed_names[:5]}")
                if row.extra_names:
                    print(f"  Extra:  {row.extra_names[:5]}")
            print()

    if not all_results:
        print("No results.")
        return

    n = len(all_results)

    def avg(key: str) -> float:
        return float(sum(getattr(r, key, 0) for r in all_results)) / n

    total_gt = sum(r.n_gt for r in all_results)
    total_pred = sum(r.n_pred for r in all_results)
    total_matched = sum(r.n_matched for r in all_results)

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
            json.dump([r.model_dump() for r in all_results], f, indent=2, ensure_ascii=False)
        print(f"\nPer-example results written to {args.output}")


if __name__ == "__main__":
    main()

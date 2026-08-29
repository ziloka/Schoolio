"""Benchmark local TinyGrad extractor vs API-based extraction on a test set.

Usage:
    uv run python scripts/benchmark_extractors.py
    uv run python scripts/benchmark_extractors.py --local-only
    uv run python scripts/benchmark_extractors.py --build-test-set
    uv run python scripts/benchmark_extractors.py --verbose --output results.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from difflib import SequenceMatcher

from dotenv import load_dotenv
from openai import AsyncOpenAI

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))

from schoolio.schedule_detection import EXTRACT_TOOL, GradedItem
from schoolio.local_extractor import LocalExtractor

load_dotenv(os.path.join(_HERE, "..", ".env"))

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"

# ── Matching helpers (pure logic, moved inline from evaluate.py) ──


def _normalize_date(d: str) -> str:
    parts = d.strip().replace("-", "/").split("/")
    if len(parts) >= 2:
        try:
            return f"{int(parts[0])}/{int(parts[1])}"
        except ValueError:
            pass
    return d.strip().lower()


def _name_sim(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio()


def _item_key(item: dict | GradedItem):
    d = item.due_date if isinstance(item, GradedItem) else item.get("due_date", "")
    t = item.type if isinstance(item, GradedItem) else item.get("type", "")
    return (_normalize_date(d), t.lower().strip())


def match_items(predicted: list, ground_truth: list):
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
    return matched, extra, gt_remaining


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


def parse_gt(gt_msg: dict) -> list:
    """Parse ground truth items from an assistant message dict.
    Handles both tool_calls and raw JSON content formats."""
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


# ── Test data generation ──


async def _process_one_pdf(
    fname: str, pdf_dir: str, base_url: str, api_key: str, model: str
) -> dict | None:
    """Process a single PDF and return a test example dict, or None on failure."""
    import fitz
    from schoolio.schedule_detection import find_schedule_pages, extract_schedule_text

    client = AsyncOpenAI(base_url=base_url, api_key=api_key)
    path = os.path.join(pdf_dir, fname)
    doc = fitz.open(path)
    schedule_pages = find_schedule_pages(doc)
    if schedule_pages:
        text = extract_schedule_text(doc, schedule_pages)
    else:
        text = "".join(page.get_text() for page in doc)
    doc.close()

    if not text.strip():
        return None

    prompt = (
        f'You are analyzing a course syllabus/schedule from "{fname}".\n\n'
        "Extract EVERY graded item from this document using the extract_graded_items tool.\n\n"
        "### Rules:\n"
        "- Include EVERY graded item — do not skip any, even if they seem minor.\n"
        "- Due dates must be in MM/DD format like '1/28' or '2/4'. Use 'TBD' if unknown.\n"
        "- Set the course_code to the course number found in the syllabus header.\n\n"
        f"### Text:\n{text}"
    )
    try:
        resp = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            tools=[EXTRACT_TOOL],
            temperature=0,
        )
        choice = resp.choices[0]
        if not choice.message.tool_calls:
            return None
        items_count = len(
            json.loads(choice.message.tool_calls[0].function.arguments).get("items", [])
        )
        return {
            "source_pdf": fname,
            "messages": [
                {"role": "user", "content": text},
                choice.message.model_dump(),
            ],
            "items_count": items_count,
        }
    except Exception:
        return None


async def build_test_set(pdf_dir: str, base_url: str, api_key: str, model: str, pdfs: list[str]) -> str:
    """Run API model on PDFs concurrently to generate test_data.jsonl."""
    out_path = os.path.join(_HERE, "test_data.jsonl")

    coros = [_process_one_pdf(f, pdf_dir, base_url, api_key, model) for f in pdfs]
    examples = []
    for coro in asyncio.as_completed(coros):
        result = await coro
        if result is None:
            continue
        examples.append(result)
        print(f"  {result['source_pdf']} ... {result['items_count']} items")

    examples.sort(key=lambda ex: ex["source_pdf"])

    with open(out_path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"\nWrote {len(examples)} examples to {out_path}")
    print("⚠️  Ground truth generated by API model — use for regression, not absolute accuracy.")
    return out_path


# ── Inference ──


async def run_api_inference(client: AsyncOpenAI, model: str, text: str) -> tuple[list, str | None]:
    try:
        resp = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": text}],
            tools=[EXTRACT_TOOL],
            temperature=0,
        )
        choice = resp.choices[0]
        if not choice.message.tool_calls:
            return [], "Model did not call extract_graded_items"
        args = choice.message.tool_calls[0].function.arguments
        if isinstance(args, str):
            args = json.loads(args)
        return args.get("items", []), None
    except Exception as e:
        return [], str(e)


# ── Output helpers ──


def _fmt(r: dict) -> str:
    if r.get("error"):
        return f"ERROR ({r['error'][:20]})"
    return f"{r['precision']:.2f}/{r['recall']:.2f}/{r['f1']:.2f}"


def _fmt_time(t: float) -> str:
    if t < 1:
        return f"{t * 1000:.0f}ms"
    return f"{t:.1f}s"


# ── Main ──


async def main():
    parser = argparse.ArgumentParser(description="Benchmark local extractor vs API-based model")
    parser.add_argument(
        "--test-file",
        default=os.path.join(_HERE, "test_data.jsonl"),
        help="Test JSONL file (default: scripts/test_data.jsonl)",
    )
    parser.add_argument(
        "--build-test-set",
        action="store_true",
        help="Generate test_data.jsonl from input_pdfs/ using the API model",
    )
    parser.add_argument("--local-only", action="store_true", help="Skip API model (no key needed)")
    parser.add_argument("--api-only", action="store_true", help="Skip local model")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show missed/extra items per example")
    parser.add_argument("--output", default=None, help="Save per-example results as JSON")
    parser.add_argument("--model", default=os.environ.get("LLM_MODEL", "google/gemini-2.5-flash"), help="API model name")
    parser.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL), help="API base URL")
    parser.add_argument("--api-key", default=os.environ.get("LLM_API_KEY", ""), help="API key")
    args = parser.parse_args()

    # ── Build test set if requested ──
    if args.build_test_set:
        pdf_dir = os.path.join(_HERE, "..", "input_pdfs")
        pdfs = sorted([f for f in os.listdir(pdf_dir) if f.lower().endswith(".pdf")])
        if not pdfs:
            print(f"No PDFs found in {pdf_dir}")
            sys.exit(1)
        if not args.api_key:
            print("ERROR: --build-test-set needs --api-key or LLM_API_KEY in .env")
            sys.exit(1)
        print(f"Building test set from {len(pdfs)} PDFs...")
        out = await build_test_set(pdf_dir, args.base_url, args.api_key, args.model, pdfs)
        args.test_file = out
        args.build_test_set = False

    # ── Verify test file ──
    if not os.path.exists(args.test_file):
        print(f"Test file not found: {args.test_file}")
        print("  Generate one: uv run python scripts/benchmark_extractors.py --build-test-set")
        sys.exit(1)

    with open(args.test_file, encoding="utf-8") as f:
        examples = [json.loads(line) for line in f if line.strip()]
    print(f"Test examples: {len(examples)}\n")

    # ── Initialize models ──
    extractor: LocalExtractor | None = None
    if not args.api_only:
        model_path = LocalExtractor.default_model_path()
        if not os.path.exists(model_path):
            print(f"Local weights not found at {model_path}")
            print(f"  Train first: uv run python {_HERE}/train_local_extractor.py")
            sys.exit(1)
        extractor = LocalExtractor(window_size=512, stride=384)
        extractor.load(model_path)
        print(f"Local model: {extractor.window_size}-token window, {extractor.stride}-token stride")

    client: AsyncOpenAI | None = None
    if not args.local_only:
        if not args.api_key:
            print("ERROR: LLM_API_KEY not set. Pass --api-key or set in .env")
            sys.exit(1)
        client = AsyncOpenAI(base_url=args.base_url, api_key=args.api_key)
        print(f"API model:  {args.model} @ {args.base_url}")

    print()

    # ── Run benchmark ──
    local_results: list[dict] = []
    api_results: list[dict] = []
    all_data: list[tuple[str, dict | None, dict | None]] = []

    sem = asyncio.Semaphore(4)

    async def process_one(ex: dict) -> tuple[str, dict | None, dict | None]:
        async with sem:
            source = ex.get("source_pdf", "?")
            content = ex["messages"][0]["content"]
            gt_msg = ex["messages"][1]
            try:
                gt_items = parse_gt(gt_msg)
            except (json.JSONDecodeError, KeyError, IndexError):
                return source, None, None

            local_row = None
            if extractor is not None:
                t0 = time.perf_counter()
                local_items = await asyncio.to_thread(extractor.extract, content)
                local_time = time.perf_counter() - t0
                local_row = evaluate_example(local_items, gt_items)
                local_row["source"] = source
                local_row["latency"] = local_time

            api_row = None
            if client is not None:
                t0 = time.perf_counter()
                api_items, error = await run_api_inference(client, args.model, content)
                api_time = time.perf_counter() - t0
                if error:
                    api_row = {
                        "source": source,
                        "n_gt": len(gt_items),
                        "n_pred": 0,
                        "n_matched": 0,
                        "precision": 0.0,
                        "recall": 0.0,
                        "f1": 0.0,
                        "avg_name_sim": 0.0,
                        "name_exact_rate": 0.0,
                        "latency": api_time,
                        "error": error,
                    }
                else:
                    api_row = evaluate_example(api_items, gt_items)
                    api_row["source"] = source
                    api_row["latency"] = api_time

            return source, local_row, api_row

    tasks = [asyncio.create_task(process_one(ex)) for ex in examples]
    for coro in asyncio.as_completed(tasks):
        source, local_row, api_row = await coro
        if source is None:
            continue

        all_data.append((source, local_row, api_row))
        if local_row is not None:
            local_results.append(local_row)
        if api_row is not None:
            api_results.append(api_row)

        local_str = "ERROR (bad gt)" if local_row is None and extractor else _fmt(local_row) if local_row else "N/A"
        api_str = "ERROR (bad gt)" if api_row is None and client else _fmt(api_row) if api_row else "N/A"
        local_t = f" {_fmt_time(local_row['latency'])}" if local_row else ""
        api_t = f" {_fmt_time(api_row['latency'])}" if api_row else ""
        print(f"  [{source:22s}]  Local: {local_str:20s}{local_t}  API: {api_str:20s}{api_t}")

        if args.verbose:
            if local_row and local_row.get("missed_names"):
                print(f"    Local missed: {local_row['missed_names'][:5]}")
            if local_row and local_row.get("extra_names"):
                print(f"    Local extra:  {local_row['extra_names'][:5]}")
            if api_row and api_row.get("missed_names"):
                print(f"    API   missed: {api_row['missed_names'][:5]}")
            if api_row and api_row.get("extra_names"):
                print(f"    API   extra:  {api_row['extra_names'][:5]}")

    # ── Summary ──
    print()
    print("═" * 66)

    def avg(rows: list[dict], key: str) -> float:
        return sum(r.get(key, 0) for r in rows) / len(rows) if rows else 0.0

    def corpus_recall(rows: list[dict]) -> float:
        total_matched = sum(r.get("n_matched", 0) for r in rows)
        total_gt = sum(r.get("n_gt", 0) for r in rows)
        return total_matched / total_gt if total_gt else 0.0

    def corpus_precision(rows: list[dict]) -> float:
        total_matched = sum(r.get("n_matched", 0) for r in rows)
        total_pred = sum(r.get("n_pred", 0) for r in rows)
        return total_matched / total_pred if total_pred else 0.0

    parts = []
    if local_results:
        parts.append(
            f"  Local ({len(local_results)} examples)\n"
            f"    Avg precision:       {avg(local_results, 'precision'):.3f}\n"
            f"    Avg recall:          {avg(local_results, 'recall'):.3f}\n"
            f"    Avg F1:              {avg(local_results, 'f1'):.3f}\n"
            f"    Avg name similarity: {avg(local_results, 'avg_name_sim'):.3f}\n"
            f"    Corpus precision:    {corpus_precision(local_results):.3f}\n"
            f"    Corpus recall:       {corpus_recall(local_results):.3f}\n"
            f"    Avg latency:         {_fmt_time(avg(local_results, 'latency'))}\n"
        )
    if api_results:
        parts.append(
            f"  API ({len(api_results)} examples)\n"
            f"    Avg precision:       {avg(api_results, 'precision'):.3f}\n"
            f"    Avg recall:          {avg(api_results, 'recall'):.3f}\n"
            f"    Avg F1:              {avg(api_results, 'f1'):.3f}\n"
            f"    Avg name similarity: {avg(api_results, 'avg_name_sim'):.3f}\n"
            f"    Corpus precision:    {corpus_precision(api_results):.3f}\n"
            f"    Corpus recall:       {corpus_recall(api_results):.3f}\n"
            f"    Avg latency:         {_fmt_time(avg(api_results, 'latency'))}\n"
        )

    print("\n\n".join(parts))
    print("═" * 66)

    if args.output:
        out = {"local": local_results, "api": api_results}
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"Saved to {args.output}")


if __name__ == "__main__":
    asyncio.run(main())
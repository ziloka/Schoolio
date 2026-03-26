"""Generate synthetic syllabus training data.

Uses a large teacher model to generate realistic syllabus documents from seed
examples, producing labeled training data for the extraction fine-tuning pipeline.

Usage:
    python scripts/generate_synthetic_data.py -n 100
    python scripts/generate_synthetic_data.py -n 2000 --workers 16
    python scripts/generate_synthetic_data.py --base-url https://api.groq.com/openai/v1 --api-key gsk_... --model llama-3.3-70b-versatile
    python scripts/generate_synthetic_data.py --test          # dry run, 1 example per seed
    python scripts/generate_synthetic_data.py --seed-index 2  # specific seed only
"""

import argparse
import asyncio
import json
import os

from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

from schoolio.datagen.generator import SyllabusGenerator
from schoolio.datagen.formatting import build_example
from schoolio.datagen.seeds import SEED_EXAMPLES


async def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic syllabus dataset for assignment extraction training"
    )
    parser.add_argument("--output", "-o", type=str, default=os.path.join(os.path.dirname(__file__), "synthetic_data.jsonl"),
                        help="Output file path (JSONL, default: scripts/synthetic_data.jsonl)")
    parser.add_argument("--count", "-n", type=int, default=100,
                        help="Number of examples to generate")
    parser.add_argument("--easy", type=float, default=0.25,
                        help="Proportion of easy examples (default: 0.25)")
    parser.add_argument("--medium", type=float, default=0.50,
                        help="Proportion of medium examples (default: 0.50)")
    parser.add_argument("--hard", type=float, default=0.25,
                        help="Proportion of hard examples (default: 0.25)")
    parser.add_argument("--workers", "-w", type=int, default=8,
                        help="Max concurrent API requests (default: 8)")
    parser.add_argument("--rpm", type=int, default=60,
                        help="Max requests per minute to avoid rate limits (default: 60)")
    parser.add_argument("--base-url", type=str, default=None,
                        help="OpenAI-compatible API base URL (e.g., https://api.groq.com/openai/v1)")
    parser.add_argument("--api-key", type=str, default=None,
                        help="API key (falls back to LLM_API_KEY env var)")
    parser.add_argument("--model", type=str, default=None,
                        help="Model name (falls back to LLM_MODEL env var, then gpt-4o-mini)")
    parser.add_argument("--test", action="store_true",
                        help="Test mode: generate 1 example per seed and print to stdout")
    parser.add_argument("--seed-index", type=int, default=None,
                        help="Generate from a specific seed index only (0-based)")

    args = parser.parse_args()

    total_pct = args.easy + args.medium + args.hard
    if abs(total_pct - 1.0) > 0.01:
        print(f"Warning: difficulty proportions sum to {total_pct}, normalizing...")
        args.easy /= total_pct
        args.medium /= total_pct
        args.hard /= total_pct

    generator = SyllabusGenerator(
        api_key=args.api_key,
        base_url=args.base_url,
        model=args.model,
        requests_per_minute=args.rpm,
    )

    if args.test:
        print("=" * 60)
        print("TEST MODE: Generating 1 example per seed")
        print("=" * 60)

        seeds = SEED_EXAMPLES
        if args.seed_index is not None:
            seeds = [SEED_EXAMPLES[args.seed_index]]

        for i, seed in enumerate(seeds):
            print(f"\n{'=' * 60}")
            print(f"SEED {i}: {seed['course_info']['name']}")
            print("=" * 60)

            doc, config = await generator.generate_variant(seed)
            example = build_example(doc, seed, config, i)
            print(f"Config: {config.format_type.value}, {config.date_style.value}, "
                  f"{config.noise_level.value}, {config.structure_type.value}")
            print(f"Difficulty: {config.difficulty}")
            print("-" * 40)
            print(doc)
            print("\nGround truth:")
            items = example["messages"][2]["tool_calls"][0]["function"]["arguments"]["items"]
            print(json.dumps(items, indent=2))
            print()

        return

    print(f"Generating {args.count} examples ({args.workers} concurrent, {args.rpm} RPM max)")
    print(f"Difficulty: easy={args.easy:.0%}  medium={args.medium:.0%}  hard={args.hard:.0%}")
    print(f"Model: {generator.model}\n")

    with tqdm(total=args.count, unit="ex") as pbar:
        def on_error(idx: int, error: Exception):
            tqdm.write(f"[error] item {idx}: {error}")

        dataset = await generator.generate_dataset(
            target_count=args.count,
            difficulty_distribution={
                "easy": args.easy,
                "medium": args.medium,
                "hard": args.hard,
            },
            concurrency=args.workers,
            progress_callback=pbar.update,
            on_error=on_error,
        )

    with open(args.output, "w", encoding="utf-8") as f:
        for example in dataset:
            f.write(json.dumps(example) + "\n")

    print(f"\nSaved {len(dataset)} examples to {args.output}")

    difficulty_counts: dict = {}
    for ex in dataset:
        d = ex["scenario"]["difficulty"]
        difficulty_counts[d] = difficulty_counts.get(d, 0) + 1

    print("\nDifficulty breakdown:")
    for diff, count in sorted(difficulty_counts.items()):
        print(f"  {diff}: {count} ({count / len(dataset) * 100:.1f}%)")


if __name__ == "__main__":
    asyncio.run(main())

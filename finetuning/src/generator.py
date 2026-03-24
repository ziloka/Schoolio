#!/usr/bin/env python3
"""
Synthetic Syllabus Dataset Generator
=====================================
Generates realistic academic syllabus documents from structured ground truth data.
Designed for training assignment extraction models.

Usage:
    python generator.py --output dataset.jsonl --count 2000
    python generator.py --output dataset.jsonl --count 100 --test  # dry run
    python generator.py --base-url https://api.groq.com/openai/v1 --api-key gsk_... --model llama-3.3-70b-versatile
"""

import argparse
import json
import os
import random
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv
from openai import OpenAI

from config import DateStyle, FormatType, GenerationConfig, NoiseLevel, StructureType
from formatting import build_example, build_generation_prompt
from rate_limiter import RateLimiter
from seeds import SEED_EXAMPLES

load_dotenv()


class SyllabusGenerator:
    """Generates synthetic syllabus documents from seed examples."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        requests_per_minute: int = 60,
    ):
        self.client = OpenAI(
            api_key=api_key or os.environ.get("LLM_API_KEY", ""),
            base_url=base_url or os.environ.get("LLM_BASE_URL") or None,
        )
        self.model = model or os.environ.get("LLM_MODEL", "gpt-4o-mini")
        self.rate_limiter = RateLimiter(requests_per_minute)

    def random_config(self, difficulty_target: Optional[str] = None) -> GenerationConfig:
        max_attempts = 50
        for _ in range(max_attempts):
            config = GenerationConfig(
                format_type=random.choice(list(FormatType)),
                date_style=random.choice(list(DateStyle)),
                noise_level=random.choice(list(NoiseLevel)),
                structure_type=random.choice(list(StructureType)),
            )
            if difficulty_target is None or config.difficulty == difficulty_target:
                return config
        return config

    def generate_variant(
        self,
        seed_json: Dict,
        config: Optional[GenerationConfig] = None,
    ) -> Tuple[str, GenerationConfig]:
        """Generate a single syllabus document. Thread-safe."""
        if config is None:
            config = self.random_config()

        prompt = build_generation_prompt(seed_json, config)
        self.rate_limiter.acquire()

        response = self.client.chat.completions.create(
            model=self.model,
            max_tokens=2000,
            messages=[{"role": "user", "content": prompt}],
        )

        return response.choices[0].message.content, config

    def generate_dataset(
        self,
        target_count: int = 2000,
        difficulty_distribution: Optional[Dict[str, float]] = None,
        seeds: Optional[List[Dict]] = None,
        workers: int = 8,
        progress_callback=None,
    ) -> List[Dict]:
        """
        Generate a full dataset concurrently.
        Each worker writes its result to its own temp file — no shared state or locks.

        Returns:
            List of training examples in messages format.
        """
        if seeds is None:
            seeds = SEED_EXAMPLES

        if difficulty_distribution is None:
            difficulty_distribution = {"easy": 0.25, "medium": 0.50, "hard": 0.25}

        difficulty_counts = {
            diff: int(target_count * pct)
            for diff, pct in difficulty_distribution.items()
        }
        total_assigned = sum(difficulty_counts.values())
        if total_assigned < target_count:
            difficulty_counts["medium"] += target_count - total_assigned

        # Build flat list of (index, seed, difficulty) work items
        work_items: List[Tuple[int, Dict, str]] = []
        for difficulty, count in difficulty_counts.items():
            variants_per_seed = max(1, count // len(seeds))
            extra = count % len(seeds)
            for i, seed in enumerate(seeds):
                n = variants_per_seed + (1 if i < extra else 0)
                for _ in range(n):
                    work_items.append((len(work_items), seed, difficulty))

        tmp_dir = Path(tempfile.mkdtemp(prefix="syllabus_gen_"))

        def process_item(idx: int, seed: Dict, difficulty: str):
            config = self.random_config(difficulty_target=difficulty)
            document_text, config = self.generate_variant(seed, config)
            example = build_example(document_text, seed, config, idx)
            (tmp_dir / f"{idx}.json").write_text(json.dumps(example), encoding="utf-8")

        completed = 0
        completed_lock = threading.Lock()

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(process_item, idx, seed, diff): idx
                for idx, seed, diff in work_items
            }

            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as e:
                    print(f"Error generating variant: {e}")

                with completed_lock:
                    completed += 1
                    current = completed

                if progress_callback:
                    progress_callback(current, target_count)

        # Collect results in index order, clean up temp dir
        dataset = []
        for idx in range(len(work_items)):
            p = tmp_dir / f"{idx}.json"
            if p.exists():
                dataset.append(json.loads(p.read_text(encoding="utf-8")))
                p.unlink()
        tmp_dir.rmdir()

        return dataset


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic syllabus dataset for assignment extraction training"
    )
    parser.add_argument("--output", "-o", type=str, default="syllabus_dataset.jsonl",
                        help="Output file path (JSONL)")
    parser.add_argument("--count", "-n", type=int, default=100,
                        help="Number of examples to generate")
    parser.add_argument("--easy", type=float, default=0.25,
                        help="Proportion of easy examples (default: 0.25)")
    parser.add_argument("--medium", type=float, default=0.50,
                        help="Proportion of medium examples (default: 0.50)")
    parser.add_argument("--hard", type=float, default=0.25,
                        help="Proportion of hard examples (default: 0.25)")
    parser.add_argument("--workers", "-w", type=int, default=8,
                        help="Number of concurrent threads (default: 8)")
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
                        help="Generate from a specific seed index only (0-12)")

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

            doc, config = generator.generate_variant(seed)
            example = build_example(doc, seed, config, i)
            print(f"Config: {config.format_type.value}, {config.date_style.value}, "
                  f"{config.noise_level.value}, {config.structure_type.value}")
            print(f"Difficulty: {config.difficulty}")
            print("-" * 40)
            print(doc)
            print("\nGround truth:")
            print(example["messages"][2]["content"])
            print()

        return

    print(f"Generating {args.count} examples with {args.workers} workers at {args.rpm} RPM...")
    print(f"Difficulty distribution: easy={args.easy:.0%}, medium={args.medium:.0%}, hard={args.hard:.0%}")
    print(f"Model: {generator.model}")

    def progress(current, total):
        if current % 10 == 0 or current == total:
            pct = current / total * 100
            print(f"Progress: {current}/{total} ({pct:.1f}%)")

    dataset = generator.generate_dataset(
        target_count=args.count,
        difficulty_distribution={
            "easy": args.easy,
            "medium": args.medium,
            "hard": args.hard,
        },
        workers=args.workers,
        progress_callback=progress,
    )

    with open(args.output, "w", encoding="utf-8") as f:
        for example in dataset:
            f.write(json.dumps(example) + "\n")

    print(f"\nSaved {len(dataset)} examples to {args.output}")

    difficulty_counts: Dict[str, int] = {}
    for ex in dataset:
        d = ex["scenario"]["difficulty"]
        difficulty_counts[d] = difficulty_counts.get(d, 0) + 1

    print("\nDifficulty breakdown:")
    for diff, count in sorted(difficulty_counts.items()):
        print(f"  {diff}: {count} ({count / len(dataset) * 100:.1f}%)")


if __name__ == "__main__":
    main()

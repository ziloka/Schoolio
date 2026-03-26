import asyncio
import os
import random
from typing import Callable, Dict, List, Optional, Tuple

from openai import AsyncOpenAI

from schoolio.datagen.config import DateStyle, FormatType, GenerationConfig, NoiseLevel, StructureType
from schoolio.datagen.formatting import build_example, build_generation_prompt
from schoolio.datagen.rate_limiter import RateLimiter
from schoolio.datagen.seeds import SEED_EXAMPLES


class SyllabusGenerator:
    """Generates synthetic syllabus documents from seed examples."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        requests_per_minute: int = 60,
    ):
        self.client = AsyncOpenAI(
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

    async def generate_variant(
        self,
        seed_json: Dict,
        config: Optional[GenerationConfig] = None,
    ) -> Tuple[str, GenerationConfig]:
        """Generate a single syllabus document."""
        if config is None:
            config = self.random_config()

        prompt = build_generation_prompt(seed_json, config)
        await self.rate_limiter.acquire()

        response = await self.client.chat.completions.create(
            model=self.model,
            max_tokens=2000,
            messages=[{"role": "user", "content": prompt}],
        )

        return response.choices[0].message.content, config

    async def generate_dataset(
        self,
        target_count: int = 2000,
        difficulty_distribution: Optional[Dict[str, float]] = None,
        seeds: Optional[List[Dict]] = None,
        concurrency: int = 8,
        progress_callback: Optional[Callable[[], None]] = None,
        on_error: Optional[Callable[[int, Exception], None]] = None,
    ) -> List[Dict]:
        """Generate a full dataset concurrently.

        Uses asyncio.Semaphore to cap the number of in-flight API requests.
        progress_callback is called after every item (success or failure).
        on_error is called immediately when a request fails.

        Returns:
            List of training examples in messages format, in index order.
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

        results: List[Optional[Dict]] = [None] * len(work_items)
        sem = asyncio.Semaphore(concurrency)

        async def process_item(idx: int, seed: Dict, difficulty: str):
            async with sem:
                try:
                    config = self.random_config(difficulty_target=difficulty)
                    document_text, config = await self.generate_variant(seed, config)
                    results[idx] = build_example(document_text, seed, config, idx)
                except Exception as e:
                    if on_error:
                        on_error(idx, e)
                    else:
                        print(f"Error on item {idx}: {e}")
                finally:
                    if progress_callback:
                        progress_callback()

        await asyncio.gather(*[process_item(idx, seed, diff) for idx, seed, diff in work_items])
        return [r for r in results if r is not None]

"""Generate synthetic training data without requiring any PDFs.

A large model is asked to generate realistic course schedule text AND the
corresponding ground-truth JSON in a single API call. Diversity is driven by
a decision tree that varies course type, schedule format, date style, item
density, and quirks/noise. API calls are parallelized with ThreadPoolExecutor.

Usage:
    # Reads LLM_MODEL, LLM_BASE_URL, LLM_API_KEY from finetuning/.env
    python finetuning/generate_synthetic_data.py --n 200
    python finetuning/generate_synthetic_data.py --n 100 --workers 8
    python finetuning/generate_synthetic_data.py --n 50 --output finetuning/synthetic_data.jsonl

Output is appended to (or creates) finetuning/synthetic_data.jsonl.
"""

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, asdict
from typing import List, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ValidationError

_HERE = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(_HERE, ".env"))
load_dotenv(os.path.join(_HERE, "..", ".env"))

from schedule_detection import GradedItem, GradedItemType


# ---------------------------------------------------------------------------
# System prompt — must match generate_training_data.py exactly
# ---------------------------------------------------------------------------

EXTRACTION_SYSTEM_PROMPT = (
    "You are a precise data extractor. Extract every graded item from the provided "
    "course schedule text and return them as a JSON array. Each object must have "
    "exactly 3 fields: name (string), due_date (MM/DD format like \"1/28\"), and "
    "type (one of: assignment, quiz, exam, lab, project, homework). "
    "Do not skip any item. Do not add items that are not in the text."
)

USER_PROMPT_TEMPLATE = "### Schedule Text:\n{schedule_text}"


# ---------------------------------------------------------------------------
# Decision tree axes
# ---------------------------------------------------------------------------

# (label, pool of item types that are natural for this course)
COURSE_TYPES = [
    ("Computer Science / Programming",  ["assignment", "lab", "quiz", "exam", "project"]),
    ("Mathematics",                      ["homework", "quiz", "exam"]),
    ("English / Writing",                ["assignment", "project", "exam", "homework"]),
    ("Biology",                          ["lab", "quiz", "exam", "homework"]),
    ("Chemistry",                        ["lab", "quiz", "exam", "homework"]),
    ("Physics",                          ["homework", "lab", "quiz", "exam"]),
    ("History / Political Science",      ["assignment", "exam", "project", "quiz"]),
    ("Business / Management",            ["project", "exam", "assignment", "quiz"]),
    ("Nursing / Health Sciences",        ["exam", "lab", "assignment", "quiz"]),
    ("Psychology / Sociology",           ["exam", "assignment", "quiz", "project"]),
    ("Art / Design",                     ["project", "assignment", "lab"]),
    ("Economics",                        ["homework", "exam", "quiz", "project"]),
]

FORMATS = [
    "A plain table with columns like 'Date', 'Topic / Reading', and 'Assignment Due'. Use simple ASCII alignment.",
    "A weekly breakdown: 'Week 1 (Jan 13–17):', followed by indented lines for each day's activities and due items.",
    "A date-anchored bullet list: each date as a header, followed by indented bullet points for topics and due items.",
    "A numbered list of assignments, each with a due date inline (e.g., '3. Homework 2 — due 2/10').",
    "Prose paragraphs organized by month, describing what is due each week in full sentences.",
    "A module/unit structure: 'Unit 1: [Topic]', 'Unit 2: [Topic]' with assignments and dates listed under each.",
    "A calendar-style grid described in text, organized by week row with Mon/Wed/Fri columns.",
    "A mixed format: the first half uses a table, the second half switches to a bullet list.",
]

DATE_STYLES = [
    "Use MM/DD format only (e.g., 1/28, 2/4, 3/17).",
    "Use spelled-out month and day (e.g., January 28, February 4, March 17).",
    "Use abbreviated month (e.g., Jan 28, Feb 4, Mar 17).",
    "Use day-of-week plus MM/DD (e.g., Mon 1/28, Wed 2/4).",
    "Mix formats inconsistently — some entries use MM/DD, others spell out the month.",
]

# (label, n_items range)
DENSITIES = [
    ("light",   (5, 9)),
    ("medium",  (10, 16)),
    ("heavy",   (17, 25)),
]

SEMESTERS = [
    ("Spring 2025", "mid-January", "early May"),
    ("Fall 2024",   "late August", "mid-December"),
    ("Summer 2025", "early June",  "late July"),
    ("Spring 2024", "mid-January", "early May"),
    ("Fall 2025",   "late August", "mid-December"),
]

# None means clean output; strings add noise/realism
QUIRKS = [
    None,
    "Mix in a few non-graded events (e.g., review sessions, office hours, holidays) so the extractor must ignore them.",
    "Use shorthand abbreviations for some items (e.g., 'HW3', 'Q2', 'Lab Rpt') mixed with full names.",
    "Include some vague item names common in real syllabi (e.g., 'Midterm Exam', 'Final Project', 'Lab Report #2').",
    "Make a few items reference chapter numbers in their names (e.g., 'Ch. 5 Homework', 'Reading Quiz – Ch. 9').",
    "Add module/unit headers between sections of the schedule (e.g., 'Unit 2: Data Structures begins Feb 10').",
    "Include one or two items listed as 'TBA' with no date — do NOT include these in the items array.",
    "Use inconsistent capitalization and minor typos in some assignment names.",
]


# ---------------------------------------------------------------------------
# Scenario sampling
# ---------------------------------------------------------------------------

@dataclass
class ScenarioSpec:
    index: int
    course_type: str
    item_type_pool: List[str]
    format_desc: str
    date_style: str
    density_label: str
    n_items: int
    semester: str
    semester_start: str
    semester_end: str
    quirk: Optional[str]
    seed: int

    @classmethod
    def sample(cls, index: int, rng: random.Random) -> "ScenarioSpec":
        course_label, type_pool = rng.choice(COURSE_TYPES)
        density_label, (lo, hi) = rng.choice(DENSITIES)
        semester_label, sem_start, sem_end = rng.choice(SEMESTERS)
        return cls(
            index=index,
            course_type=course_label,
            item_type_pool=type_pool,
            format_desc=rng.choice(FORMATS),
            date_style=rng.choice(DATE_STYLES),
            density_label=density_label,
            n_items=rng.randint(lo, hi),
            semester=semester_label,
            semester_start=sem_start,
            semester_end=sem_end,
            quirk=rng.choice(QUIRKS),
            seed=rng.randint(0, 2**32),
        )

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Generation prompt
# ---------------------------------------------------------------------------

def build_generation_prompt(spec: ScenarioSpec) -> str:
    type_list = ", ".join(spec.item_type_pool)
    quirk_line = f"\n- Special instruction: {spec.quirk}" if spec.quirk else ""
    return f"""\
You are creating a synthetic training example for a course schedule extractor.

Generate a realistic course schedule page for a **{spec.course_type}** course, then extract all graded items from it.

**Schedule requirements:**
- Format: {spec.format_desc}
- Date style: {spec.date_style}
- Semester: {spec.semester} (runs from {spec.semester_start} to {spec.semester_end})
- Number of graded items: approximately {spec.n_items}
- Item types to include (use a natural mix): {type_list}{quirk_line}

**Output format (JSON only, no other text):**
{{
  "schedule_text": "<the raw schedule text as plain text, exactly as it would appear in a syllabus>",
  "items": [
    {{"name": "...", "due_date": "M/DD", "type": "..."}}
  ]
}}

Rules for "items":
- due_date must always be in M/DD format (e.g., "1/28", "3/5") regardless of how dates appear in the text
- type must be one of: assignment, quiz, exam, lab, project, homework
- Only include graded items with a specific due date — exclude office hours, lectures, review sessions, holidays, TBA items
- Every item in the text with a date must appear in the array — do not skip any
"""


# ---------------------------------------------------------------------------
# Pydantic models for generation output
# ---------------------------------------------------------------------------

class _SyntheticOutput(BaseModel):
    schedule_text: str
    items: List[GradedItem]


# ---------------------------------------------------------------------------
# Single-example generation (runs in thread)
# ---------------------------------------------------------------------------

def generate_one(
    client: OpenAI,
    model: str,
    spec: ScenarioSpec,
    max_retries: int = 2,
) -> Optional[dict]:
    prompt = build_generation_prompt(spec)

    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0.9,  # high temp for diversity
                seed=spec.seed,
            )
            raw = response.choices[0].message.content
            parsed = json.loads(raw)
            validated = _SyntheticOutput.model_validate(parsed)

            if not validated.items:
                return None  # empty items — skip

            items_json = [item.model_dump() for item in validated.items]
            user_content = USER_PROMPT_TEMPLATE.format(
                schedule_text=validated.schedule_text
            )

            return {
                "messages": [
                    {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": json.dumps(items_json, ensure_ascii=False)},
                ],
                "source": "synthetic",
                "scenario": spec.to_dict(),
            }

        except (json.JSONDecodeError, ValidationError, KeyError) as e:
            if attempt < max_retries:
                time.sleep(1)
                continue
            return None
        except Exception as e:
            # Rate limit or network error — back off and retry
            if attempt < max_retries:
                time.sleep(2 ** attempt)
                continue
            return None

    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic training data using a decision-tree-driven teacher model."
    )
    parser.add_argument(
        "--n", type=int, default=100,
        help="Number of examples to generate (default: 100)"
    )
    parser.add_argument(
        "--workers", type=int, default=4,
        help="Parallel API workers (default: 4)"
    )
    parser.add_argument(
        "--model", default=os.environ.get("LLM_MODEL"),
        help="Teacher model (default: $LLM_MODEL)"
    )
    parser.add_argument(
        "--base-url", default=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"),
        help="OpenAI-compatible API base URL (default: $LLM_BASE_URL)"
    )
    parser.add_argument(
        "--api-key", default=os.environ.get("LLM_API_KEY", "ollama"),
        help="API key (default: $LLM_API_KEY)"
    )
    parser.add_argument(
        "--output",
        default=os.path.join(_HERE, "synthetic_data.jsonl"),
        help="Output JSONL file (default: finetuning/synthetic_data.jsonl)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for scenario sampling (default: 42)"
    )
    parser.add_argument(
        "--append", action="store_true",
        help="Append to existing output file instead of overwriting"
    )
    args = parser.parse_args()

    if not args.model:
        print("Error: --model is required (or set LLM_MODEL in finetuning/.env)")
        sys.exit(1)

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)

    # Sample N scenarios from the decision tree
    rng = random.Random(args.seed)
    scenarios = [ScenarioSpec.sample(i, rng) for i in range(args.n)]

    # Print decision tree coverage summary
    from collections import Counter
    course_counts = Counter(s.course_type for s in scenarios)
    format_counts = Counter(s.format_desc[:40] for s in scenarios)
    density_counts = Counter(s.density_label for s in scenarios)
    print(f"Generating {args.n} examples with {args.workers} workers")
    print(f"Model: {args.model} @ {args.base_url}")
    print(f"\nScenario distribution:")
    print(f"  Course types: {dict(course_counts.most_common(4))} ...")
    print(f"  Densities: {dict(density_counts)}")
    print(f"  With quirks: {sum(1 for s in scenarios if s.quirk)}/{args.n}")
    print()

    results = []
    errors = 0
    completed = 0

    mode = "a" if args.append else "w"
    out_file = open(args.output, mode, encoding="utf-8")

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(generate_one, client, args.model, spec): spec
                for spec in scenarios
            }

            for future in as_completed(futures):
                spec = futures[future]
                completed += 1

                result = future.result()
                if result is not None:
                    out_file.write(json.dumps(result, ensure_ascii=False) + "\n")
                    out_file.flush()
                    results.append(result)
                    n_items = len(json.loads(result["messages"][2]["content"]))
                    print(
                        f"  [{completed}/{args.n}] ok — {spec.course_type[:30]:<30} "
                        f"{spec.density_label:<6} {n_items} items"
                    )
                else:
                    errors += 1
                    print(
                        f"  [{completed}/{args.n}] SKIP — {spec.course_type[:30]} "
                        f"(index {spec.index})"
                    )
    finally:
        out_file.close()

    print(f"\nDone: {len(results)} examples written to {args.output}")
    print(f"      {errors} skipped (parse errors / empty output)")

    # Coverage report
    if results:
        all_items = []
        for r in results:
            all_items.extend(json.loads(r["messages"][2]["content"]))
        type_counts = Counter(item.get("type") for item in all_items)
        print(f"\nItem type coverage across all examples:")
        for t, c in sorted(type_counts.items(), key=lambda x: -x[1]):
            print(f"  {t:<12} {c}")


if __name__ == "__main__":
    main()

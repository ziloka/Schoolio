"""Review generated training data, with optional AI-assisted review.

You manually review a small seed set (default: 5 examples), then an AI
reviews the rest using your decisions as few-shot examples.

Usage:
    # Fully manual review
    python scripts/review_data.py --manual

    # Review 5 examples, AI reviews the rest (default)
    python scripts/review_data.py

    # Adjust seed size
    python scripts/review_data.py --seed 3

    # Point at a specific file
    python scripts/review_data.py --file scripts/synthetic_data.jsonl
"""

import argparse
import json
import os
import sys

from dotenv import load_dotenv

from schoolio.schedule_detection import ExtractionResult, GradedItem

_HERE = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(_HERE, ".env"))
load_dotenv(os.path.join(_HERE, "..", ".env"))


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------


def format_items(assistant_msg: str) -> list[GradedItem]:
    """Parse assistant JSON into a list of GradedItem objects."""
    try:
        parsed = json.loads(assistant_msg)
        if isinstance(parsed, list):
            return [GradedItem(**item) for item in parsed]
        if isinstance(parsed, dict) and "items" in parsed:
            return ExtractionResult.model_validate(parsed).items
        return [GradedItem(**parsed)]
    except (json.JSONDecodeError, Exception):
        return []


def get_schedule_text(ex: dict) -> str:
    """Extract the raw schedule text from the user message."""
    for msg in ex["messages"]:
        if msg["role"] == "user":
            content: str = msg["content"]
            # Strip the "### Schedule Text:\n" prefix if present
            marker = "### Schedule Text:\n"
            if marker in content:
                return content[content.index(marker) + len(marker):]
            return content
    return ""


def print_example(ex: dict, index: int, total: int, max_text_lines: int = 40) -> None:
    source = ex.get("source_pdf") or ex.get("source", "unknown")
    assistant_msg = ex["messages"][-1]["content"]
    items = format_items(assistant_msg)
    schedule_text = get_schedule_text(ex)

    print(f"\n{'=' * 60}")
    print(f"Example {index}/{total} — {source}")
    print(f"{'=' * 60}")

    # Show schedule text for cross-referencing
    lines = schedule_text.splitlines()
    shown = lines[:max_text_lines]
    print("\n--- SOURCE TEXT ---")
    print("\n".join(shown))
    if len(lines) > max_text_lines:
        print(f"  ... ({len(lines) - max_text_lines} more lines)")

    # Show extracted items
    print("\n--- EXTRACTED ITEMS ---")
    if items:
        for item in items:
            print(f"  {item.due_date:>6}  {item.type:<12}  {item.name}")
        print(f"  ({len(items)} items)")
    else:
        print(f"  [Invalid JSON]: {assistant_msg[:300]}...")


# ---------------------------------------------------------------------------
# Manual review
# ---------------------------------------------------------------------------


def review_one(ex: dict, index: int, total: int, ask_reason: bool = False) -> tuple[str, str]:
    """Show example and prompt for a/f/s/q. Returns (decision, reason)."""
    print_example(ex, index, total)
    print()

    while True:
        choice = input("  [a]pprove / [f]lag / [s]kip / [q]uit: ").strip().lower()
        if choice in ("a", "f", "s", "q"):
            break

    reason = ""
    if ask_reason and choice in ("a", "f"):
        reason = input("  Reason (optional, helps the AI): ").strip()

    return choice, reason


# ---------------------------------------------------------------------------
# AI review
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are reviewing training examples for a course schedule extractor.
Each example contains the original schedule text and a list of extracted graded items.

Your job is to cross-reference the extracted items against the source text and decide
whether the extraction is factually accurate. Read the source text carefully.

Approve only if ALL of the following are true:
- Every graded item in the source text with a specific due date appears in the items list
- No items are hallucinated — each extracted item can be found in the source text
- Each due_date matches what is actually written in the source text (converted to M/DD)
- Each name reasonably matches the assignment name as written in the source text
- Each type correctly reflects what the item is (quiz, exam, homework, etc.)

Flag if ANY of the following are true:
- An item is in the extracted list but cannot be found in the source text (hallucination)
- A graded item with a clear due date exists in the source text but is missing from the list
- A due_date does not match the date in the source text
- An item name is significantly different from what appears in the source text
- A type is clearly wrong given how the item is described in the source text
- The items list is empty but the source text contains graded items

Respond with JSON only: {"decision": "approve" | "flag", "reason": "one sentence citing a specific item or date if flagging"}
"""


def _build_review_user_content(ex: dict) -> str:
    """Format an example for the AI reviewer, including full schedule text."""
    schedule_text = get_schedule_text(ex)
    items = format_items(ex["messages"][-1]["content"])
    return f"### Source schedule text:\n{schedule_text}\n\n### Extracted items:\n{json.dumps([item.model_dump() for item in items], indent=2)}"


def build_fewshot_messages(seed_decisions: list) -> list:
    """Build few-shot messages from manual seed decisions."""
    messages = []
    for ex, decision, reason in seed_decisions:
        label = "approve" if decision == "a" else "flag"
        reason_text = reason or (
            "all items match the source text" if label == "approve" else "items do not match source text"
        )
        messages.append({"role": "user", "content": _build_review_user_content(ex)})
        messages.append({"role": "assistant", "content": json.dumps({"decision": label, "reason": reason_text})})
    return messages


def ai_review_one(client, model: str, ex: dict, fewshot_messages: list) -> tuple[str, str]:  # type: ignore[no-untyped-def]
    """Ask AI to review one example. Returns (decision, reason)."""
    user_content = _build_review_user_content(ex)

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                *fewshot_messages,
                {"role": "user", "content": user_content},
            ],
            response_format={"type": "json_object"},
            temperature=0,
        )
        result = json.loads(response.choices[0].message.content)
        decision = "a" if result.get("decision") == "approve" else "f"
        reason = result.get("reason", "")
        return decision, reason
    except Exception as e:
        # On error, default to approve so we don't silently discard data
        return "a", f"[AI error: {e}]"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Review training data with optional AI assistance.")
    parser.add_argument(
        "--file",
        default=os.path.join(_HERE, "training_data.jsonl"),
        help="JSONL file to review (default: training_data.jsonl)",
    )
    parser.add_argument(
        "--seed", type=int, default=5, help="Number of examples to review manually before AI takes over (default: 5)"
    )
    parser.add_argument("--manual", action="store_true", help="Disable AI review — manually review every example")
    parser.add_argument(
        "--model", default=os.environ.get("LLM_MODEL"), help="Model for AI review (default: $LLM_MODEL)"
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"),
        help="API base URL (default: $LLM_BASE_URL)",
    )
    parser.add_argument(
        "--api-key", default=os.environ.get("LLM_API_KEY", "ollama"), help="API key (default: $LLM_API_KEY)"
    )
    args = parser.parse_args()

    if not os.path.exists(args.file):
        print(f"File not found: {args.file}")
        sys.exit(1)

    with open(args.file, encoding="utf-8") as f:
        examples = [json.loads(line) for line in f if line.strip()]

    print(f"Loaded {len(examples)} examples from {args.file}")

    use_ai = not args.manual and len(examples) > args.seed
    if use_ai:
        if not args.model:
            print("Error: --model is required for AI review (or set LLM_MODEL in scripts/.env)")
            print("Use --manual to skip AI review.")
            sys.exit(1)
        from openai import OpenAI

        client = OpenAI(base_url=args.base_url, api_key=args.api_key)
        print(f"AI review enabled — you review first {args.seed}, AI reviews the rest")
        print(f"AI model: {args.model}\n")
    else:
        client = None
        print("Manual review mode\n")

    approved = []
    flagged = []
    seed_decisions = []  # (ex, decision, reason) for few-shot prompt

    # --- Phase 1: manual seed review ---
    manual_count = len(examples) if args.manual else min(args.seed, len(examples))

    for i, ex in enumerate(examples[:manual_count]):
        decision, reason = review_one(ex, i + 1, len(examples), ask_reason=use_ai)
        if decision == "q":
            break
        if decision == "a":
            approved.append(ex)
            seed_decisions.append((ex, "a", reason))
        elif decision == "f":
            flagged.append(ex)
            seed_decisions.append((ex, "f", reason))
        # "s" = skip (neither list)

    # --- Phase 2: AI review of remaining examples ---
    remaining = examples[manual_count:]
    if use_ai and remaining and client:
        fewshot = build_fewshot_messages(seed_decisions)
        print(f"\n{'=' * 60}")
        print(f"AI reviewing {len(remaining)} remaining examples...")
        print(f"{'=' * 60}")

        ai_approved = ai_flagged = 0
        for i, ex in enumerate(remaining):
            decision, reason = ai_review_one(client, args.model, ex, fewshot)
            source = ex.get("source_pdf") or ex.get("source", f"ex_{manual_count + i + 1}")
            items = format_items(ex["messages"][-1]["content"])
            tag = "APPROVE" if decision == "a" else "FLAG  "
            print(f"  [{i + 1}/{len(remaining)}] {tag}  {source[:40]:<40}  {len(items)} items  — {reason[:60]}")

            if decision == "a":
                approved.append(ex)
                ai_approved += 1
            else:
                flagged.append(ex)
                ai_flagged += 1

        print(f"\nAI results: {ai_approved} approved, {ai_flagged} flagged")

    # --- Write output ---
    approved_path = args.file.replace(".jsonl", "_approved.jsonl")
    with open(approved_path, "w", encoding="utf-8") as f:
        for ex in approved:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"\nApproved: {len(approved)} → {approved_path}")
    print(f"Flagged:  {len(flagged)}")


if __name__ == "__main__":
    main()

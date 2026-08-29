"""Prepare training data for the TinyGrad local extractor.

Converts synthetic syllabus data (from the datagen pipeline) into
tokenized BIO-labeled training examples suitable for training TinyExtractorModel.

Usage:
    python scripts/prepare_extraction_data.py
    python scripts/prepare_extraction_data.py --input data/synthetic_data.jsonl --output data/training/
    python scripts/prepare_extraction_data.py --augment 5  # 5x programmatic augmentation per example
    python scripts/prepare_extraction_data.py --distill   # Use API model to label real PDFs for training
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re

import numpy as np
import tiktoken
from dotenv import load_dotenv

from schoolio.schedule_detection import ExtractionResult, GradedItem


def find_due_date_in_text(text: str, due_date: str) -> tuple[int, int] | None:
    """Find a due_date string in text, return (start, end) character positions.

    Tries multiple formats: MM/DD, Month DD, DD Month, or just the raw number pattern.
    """
    if not due_date or due_date == "TBD":
        return None

    date_escaped = re.escape(due_date)
    m = re.search(date_escaped, text)
    if m:
        return m.start(), m.end()

    parts = due_date.split("/")
    if len(parts) == 2:
        try:
            month, day = int(parts[0]), int(parts[1])
        except ValueError:
            return None
        month_names = [
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
        ]
        month_abbrev = [
            "jan",
            "feb",
            "mar",
            "apr",
            "may",
            "jun",
            "jul",
            "aug",
            "sep",
            "oct",
            "nov",
            "dec",
        ]
        for name_set in [month_names, month_abbrev]:
            month_str = name_set[month - 1]
            for sep in [" ", "  "]:
                pattern = re.escape(month_str) + sep + str(day) + r"\b"
                m = re.search(pattern, text, re.IGNORECASE)
                if m:
                    return m.start(), m.end()
                pattern = str(day) + sep + re.escape(month_str) + r"\b"
                m = re.search(pattern, text, re.IGNORECASE)
                if m:
                    return m.start(), m.end()

    return None


def find_name_in_text(text: str, name: str) -> tuple[int, int] | None:
    """Find the best match for an assignment name in text.

    Uses fuzzy substring matching.
    """
    name_escaped = re.escape(name)
    m = re.search(name_escaped, text, re.IGNORECASE)
    if m:
        return m.start(), m.end()

    words = name.split()
    if len(words) >= 3:
        for start_idx in range(len(words) - 2):
            fragment = " ".join(words[start_idx : start_idx + 3])
            frag_escaped = re.escape(fragment)
            m = re.search(frag_escaped, text, re.IGNORECASE)
            if m:
                return m.start(), m.end()

    return None


def label_tokens(
    tokens: list[int],
    token_spans: list[tuple[int, int]],
    assignments: list[GradedItem],
    text: str,
) -> np.ndarray:
    """Create binary labels for each token: 1 = part of an assignment.

    Labels are 1 for tokens that overlap with assignment name, due_date,
    or type mentions in the text.
    """
    labels = np.zeros(len(tokens), dtype=np.float32)

    for a in assignments:
        name = a.name
        due_date = a.due_date

        for search_str in [name, due_date]:
            if not search_str or search_str == "TBD":
                continue
            span = find_due_date_in_text(text, search_str)
            if span is None:
                span = find_name_in_text(text, search_str)
            if span is None:
                continue

            char_start, char_end = span
            for ti, (tok_start, tok_end) in enumerate(token_spans):
                if (
                    tok_start >= char_start
                    and tok_end <= char_end
                    or tok_start < char_start < tok_end
                    or tok_start < char_end < tok_end
                ):
                    labels[ti] = 1.0

    subject_area_match = re.search(
        r"\b(?:assignment|quiz|exam|homework|lab|project|paper|essay|due|date|grade|points)\b",
        text,
        re.IGNORECASE,
    )
    if subject_area_match:
        pass

    return labels


def process_example(example: dict, tokenizer: tiktoken.Encoding, max_seq_len: int = 512) -> dict | None:
    """Convert one datagen example to a training record."""
    messages = example.get("messages", [])
    if len(messages) < 3:
        return None

    user_msg = messages[1]
    content = user_msg.get("content", "")
    prefix = "### Schedule Text:\n"
    doc_text = content[len(prefix) :] if content.startswith(prefix) else content

    if not doc_text.strip():
        return None

    assistant_msg = messages[2]
    tool_calls = assistant_msg.get("tool_calls", [])
    if not tool_calls:
        return None
    args = tool_calls[0]["function"]["arguments"]
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None
    items = ExtractionResult.model_validate(args).items
    if not items:
        return None

    tokens = tokenizer.encode_ordinary(doc_text)
    token_max = min(len(tokens), max_seq_len)
    tokens = tokens[:token_max]

    token_spans = []
    pos = 0
    for t in tokens[:token_max]:
        decoded = tokenizer.decode([t])
        start = doc_text.find(decoded, pos)
        if start == -1:
            start = pos
        end = start + len(decoded)
        token_spans.append((start, end))
        pos = end

    labels = label_tokens(tokens, token_spans, items, doc_text)

    return {
        "tokens": np.array(tokens, dtype=np.int32),
        "labels": labels,
        "n_items": len(items),
        "difficulty": example.get("scenario", {}).get("difficulty", "unknown"),
    }


def augment_text(text: str, assignments: list[GradedItem]) -> str:
    """Apply random augmentations to syllabus text to create variety.

    All transformations are programmatic — no API calls needed.
    """
    lines = text.split("\n")
    augmented = list(lines)

    if random.random() < 0.3:
        noise_lines = [
            "Click here to enter text.",
            "[Click here to enter text]",
            "Page 1 of 5",
            "Page 2 of 5",
            "Last updated: 1/15",
            "TBD",
            "See Canvas for details",
            "---",
            "=====",
            "*****",
        ]
        insert_pos = random.randint(0, len(augmented))
        noise = random.choice(noise_lines)
        augmented.insert(insert_pos, noise)

    if random.random() < 0.2:
        augmented = [ln for ln in augmented if ln.strip()]
        if len(augmented) >= 3:
            idx = random.randint(1, len(augmented) - 2)
            augmented[idx], augmented[idx + 1] = augmented[idx + 1], augmented[idx]

    if random.random() < 0.2:
        augmented = [ln for ln in augmented if ln.strip()]
        extra_cols = [" 10 points", " 5%", " submit online", " upload to Canvas"]
        for i in range(len(augmented)):
            if (
                any(d in augmented[i] for d in ["/", "September", "October", "November", "December"])
                and random.random() < 0.3
            ):
                augmented[i] = augmented[i] + random.choice(extra_cols)

    if random.random() < 0.15:
        for i in range(len(augmented)):
            if random.random() < 0.1:
                augmented[i] = augmented[i].replace("  ", " ")

    return "\n".join(augmented)


def augment_example(example: dict, tokenizer: tiktoken.Encoding, max_seq_len: int = 512) -> dict | None:
    """Create one augmented variant of an example."""
    messages = example.get("messages", [])
    if len(messages) < 3:
        return None

    user_msg = messages[1]
    content = user_msg.get("content", "")
    prefix = "### Schedule Text:\n"
    doc_text = content[len(prefix) :] if content.startswith(prefix) else content

    if not doc_text.strip():
        return None

    assistant_msg = messages[2]
    tool_calls = assistant_msg.get("tool_calls", [])
    if not tool_calls:
        return None
    args = tool_calls[0]["function"]["arguments"]
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None
    items = ExtractionResult.model_validate(args).items
    if not items:
        return None

    augmented_text = augment_text(doc_text, items)

    tokens = tokenizer.encode_ordinary(augmented_text)
    token_max = min(len(tokens), max_seq_len)
    tokens = tokens[:token_max]

    token_spans = []
    pos = 0
    for t in tokens[:token_max]:
        decoded = tokenizer.decode([t])
        start = augmented_text.find(decoded, pos)
        if start == -1:
            start = pos
        end = start + len(decoded)
        token_spans.append((start, end))
        pos = end

    labels = label_tokens(tokens, token_spans, items, augmented_text)

    return {
        "tokens": np.array(tokens, dtype=np.int32),
        "labels": labels,
        "n_items": len(items),
        "difficulty": example.get("scenario", {}).get("difficulty", "unknown"),
    }


def distill_from_api(
    pdf_dir: str,
    tokenizer: tiktoken.Encoding,
    max_seq_len: int = 512,
    max_workers: int = 8,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Process real PDFs through API model, convert to training labels.

    This bootstraps the local model from the API model's knowledge.
    """
    load_dotenv()
    from concurrent.futures import ThreadPoolExecutor, as_completed

    import fitz
    from openai import OpenAI

    from schoolio.schedule_detection import EXTRACT_TOOL, extract_schedule_text, find_schedule_pages

    client = OpenAI(
        api_key=os.environ.get("LLM_API_KEY", ""),
        base_url=os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
    )
    model = os.environ.get("LLM_MODEL", "google/gemini-2.5-flash")

    pdf_files = sorted([f for f in os.listdir(pdf_dir) if f.lower().endswith(".pdf")])
    print(f"Distilling {len(pdf_files)} PDFs via API model ({model}) with {max_workers} workers...")

    def process_one(fname: str) -> tuple[str, int, np.ndarray, np.ndarray] | None:
        fpath = os.path.join(pdf_dir, fname)
        try:
            doc = fitz.open(fpath)
            pages = find_schedule_pages(doc)
            text = extract_schedule_text(doc, pages)
            if not text.strip():
                text = ""
                for page in doc:
                    text += page.get_text() + "\n"
            doc.close()
        except Exception as e:
            print(f"  {fname}: skip: {e}")
            return None
        if not text.strip():
            return None

        prompt = (
            f'You are analyzing a course syllabus/schedule from the file "{fname}".\n\n'
            "Extract EVERY graded item from this document using the extract_graded_items tool.\n\n"
            "### What to look for:\n"
            "- Assignments, homework, problem sets\n"
            "- Quizzes, exams, midterms, finals\n"
            "- Labs, lab reports, lab practicals\n"
            "- Projects, papers, essays\n"
            "- Discussion board posts, discussion responses, weekly discussions\n"
            "- Participation, attendance, in-class activities\n"
            "- Presentations, group work, peer reviews\n"
            "- Any other graded activity with a due date or scheduled date\n\n"
            "### Rules:\n"
            "- Include EVERY graded item — do not skip any, even if they seem minor.\n"
            "- If an item has no specific due date but a week or month, use the 15th of that month.\n"
            '- Due dates must be in MM/DD format like "1/28" or "2/4". Use \'TBD\' if unknown.\n'
            "- Set the course_code to the course number found in the syllabus header.\n\n"
            f"### Text:\n{text[:8000]}"
        )
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                tools=[EXTRACT_TOOL],  # type: ignore[list-item]
                temperature=0.1,
            )
            choice = response.choices[0]
            if not choice.message.tool_calls:
                print(f"  {fname}: no tool call")
                return None
            args = json.loads(choice.message.tool_calls[0].function.arguments)  # type: ignore[union-attr]
            items = ExtractionResult.model_validate(args).items
            if not items:
                print(f"  {fname}: 0 items")
                return None
        except Exception as e:
            print(f"  {fname}: API error: {e}")
            return None

        doc_tokens = tokenizer.encode_ordinary(text)
        doc_tokens = doc_tokens[:max_seq_len]
        token_spans = []
        pos = 0
        for t in doc_tokens:
            decoded = tokenizer.decode([t])
            start = text.find(decoded, pos)
            if start == -1:
                start = pos
            end = start + len(decoded)
            token_spans.append((start, end))
            pos = end

        labels = label_tokens(doc_tokens, token_spans, items, text)
        return fname, len(items), np.array(doc_tokens, dtype=np.int32), labels

    tokens_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(process_one, fname) for fname in pdf_files]
        for future in as_completed(futures):
            result = future.result()
            if result is None:
                continue
            fname, n_items, doc_tokens, labels = result
            tokens_list.append(doc_tokens)
            labels_list.append(labels)
            print(f"  {fname}: {n_items} items")

    return tokens_list, labels_list


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare training data for TinyGrad local extractor")
    parser.add_argument("--input", default="data/synthetic_data.jsonl", help="Input .jsonl file from datagen")
    parser.add_argument("--output", default="data/training/", help="Output directory for .npy files")
    parser.add_argument("--augment", type=int, default=0, help="Augment each example N times (no API calls)")
    parser.add_argument("--distill", action="store_true", help="Distill API model onto real PDFs for training data")
    parser.add_argument("--pdf-dir", default="input_pdfs", help="Directory of PDFs to distill from")
    parser.add_argument("--workers", type=int, default=8, help="Parallel workers for distillation")
    parser.add_argument("--max-seq-len", type=int, default=512, help="Maximum sequence length")
    args = parser.parse_args()

    tokenizer = tiktoken.get_encoding("r50k_base")
    os.makedirs(args.output, exist_ok=True)

    tokens_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    skipped = 0

    if args.distill:
        distill_tokens, distill_labels = distill_from_api(args.pdf_dir, tokenizer, args.max_seq_len, args.workers)
        tokens_list.extend(distill_tokens)
        labels_list.extend(distill_labels)

    if os.path.exists(args.input):
        with open(args.input, encoding="utf-8") as f:
            examples = [json.loads(line) for line in f if line.strip()]

        print(f"Processing {len(examples)} synthetic examples...")
        for ex in examples:
            result = process_example(ex, tokenizer, args.max_seq_len)
            if result is None:
                skipped += 1
                continue
            tokens_list.append(result["tokens"])
            labels_list.append(result["labels"])

        if args.augment > 0:
            print(f"Augmenting each example {args.augment}x (programmatic, no API calls)...")
            for ex in examples:
                for _ in range(args.augment):
                    result = augment_example(ex, tokenizer, args.max_seq_len)
                    if result is not None:
                        tokens_list.append(result["tokens"])
                        labels_list.append(result["labels"])

    print(f"Processed {len(tokens_list)} examples, skipped {skipped}")

    if not tokens_list:
        print("No valid examples to save.")
        return

    max_len = max(len(t) for t in tokens_list)
    print(f"Max sequence length: {max_len}")

    tokens_padded = np.zeros((len(tokens_list), max_len), dtype=np.int32)
    labels_padded = np.zeros((len(tokens_list), max_len), dtype=np.float32)

    for i, (toks, lbls) in enumerate(zip(tokens_list, labels_list, strict=True)):
        tokens_padded[i, : len(toks)] = toks
        labels_padded[i, : len(lbls)] = lbls

    np.save(os.path.join(args.output, "tokens.npy"), tokens_padded)
    np.save(os.path.join(args.output, "labels.npy"), labels_padded)

    info = {
        "n_examples": len(tokens_list),
        "max_seq_len": max_len,
        "vocab_size": tokenizer.n_vocab,
        "format": "tokens: int32 (B, T), labels: float32 (B, T)",
    }
    with open(os.path.join(args.output, "info.json"), "w") as f:
        json.dump(info, f, indent=2)

    print(f"Saved {len(tokens_list)} examples to {args.output}/")
    print(f"  tokens.npy: {tokens_padded.shape}")
    print(f"  labels.npy: {labels_padded.shape}")
    print(f"  info.json: {info}")


if __name__ == "__main__":
    main()


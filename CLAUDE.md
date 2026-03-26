# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Experimental project for extracting structured assignment data (name, due date, type) from course syllabus PDFs, with a fine-tuning pipeline to train a small local model (Granite 4.0 Nano) on teacher-generated examples.

**Extraction pipeline:**
- **`extract.py`** — Text-based extraction. Detects schedule pages via PyMuPDF, calls LLM via Ollama function calling to extract structured items.

**Fine-tuning pipeline** (`scripts/`):
1. `generate_synthetic_data.py` — Generates synthetic schedule text + labels using a decision tree for diversity; parallelized with ThreadPoolExecutor → `synthetic_data.jsonl`
2. `review_data.py` — Manual review UI: approve/flag examples → `training_data_approved.jsonl`
3. `split_data.py` — Splits approved data into `train_data.jsonl` / `test_data.jsonl`
4. `finetune.py` — QLoRA fine-tuning via Unsloth (default: Granite 4.0 350M)
5. `evaluate.py` — Runs model against test set, reports precision/recall/F1/name similarity
6. `export_to_ollama.py` — Exports fine-tuned model to GGUF for local Ollama inference

See `ROADMAP.md` for the phased plan (SFT → DPO → GRPO).

## Setup & Commands

Python `>=3.11, <3.14`. Uses **uv** as the package manager.

```bash
uv sync --locked              # Install dependencies
```

**Extraction:**
```bash
# Default: granite4:350m via local Ollama
python extract.py
python extract.py --model qwen3.5:0.8b
python extract.py --base-url https://api.groq.com/openai/v1 --api-key gsk_... --model llama-3.3-70b-versatile
python extract.py --debug         # Save annotated debug images + log
python extract.py path/to/file.pdf  # Single PDF
```

**Fine-tuning pipeline (run in order):**
```bash
# 1. Generate synthetic training data (no PDFs needed, parallel API calls)
python scripts/generate_synthetic_data.py -n 200
python scripts/generate_synthetic_data.py -n 200 --workers 8   # more parallelism
python scripts/generate_synthetic_data.py -n 200 --test        # dry run, prints to stdout

# 2. Review and approve examples
python scripts/review_data.py

# 3. Split approved data
python scripts/split_data.py

# 4. Fine-tune (Linux/WSL only — Unsloth requires CUDA)
python scripts/finetune.py
python scripts/finetune.py --base-model unsloth/granite-4.0-350m-unsloth-bnb-4bit
python scripts/finetune.py --eval-data scripts/test_data.jsonl

# 5. Evaluate — reads LLM_MODEL/LLM_BASE_URL from scripts/.env (or root .env)
python scripts/evaluate.py                                    # uses $LLM_MODEL
python scripts/evaluate.py --model granite4:350m              # baseline
python scripts/evaluate.py --model syllabus-extractor         # fine-tuned
python scripts/evaluate.py --model granite4:350m --verbose    # per-example details

# 6. Export to Ollama
python scripts/export_to_ollama.py --name syllabus-extractor
```

Docker:
```bash
docker build -f Dockerfile -t ocr-app .
```

## Architecture

### `schoolio/` package (shared library)

Installed by `uv sync`. Import as `from schoolio.X import Y` — no path manipulation needed.

- **`schoolio/schedule_detection.py`** — Page detection and text extraction. Contains keyword/date regex patterns, `find_schedule_pages()` (picks best continuous run of pages by date density), `extract_schedule_text()`, `find_schedule_keyword_y()`, `save_debug_pages()`. Defines `GradedItem` Pydantic model and `EXTRACT_TOOL` (the function-calling tool schema shared by extract and evaluate).
- **`schoolio/datagen/config.py`** — `GenerationConfig` dataclass + enums (`FormatType`, `DateStyle`, `NoiseLevel`, `StructureType`, difficulty scoring).
- **`schoolio/datagen/formatting.py`** — `build_generation_prompt()`, `build_example()` (builds JSONL training rows), `format_due_date()`.
- **`schoolio/datagen/generator.py`** — `SyllabusGenerator` class. Calls teacher model via OpenAI SDK to generate synthetic syllabus documents. Parallelized with `ThreadPoolExecutor`.
- **`schoolio/datagen/rate_limiter.py`** — Thread-safe RPM rate limiter.
- **`schoolio/datagen/seeds.py`** — Ground-truth seed examples used to generate synthetic variants.
- **`schoolio/datagen/verify.py`** — `SyllabusVerifier`: checks that generated documents contain the expected assignments and dates.

### Root scripts
- **`extract.py`** — Text-based pipeline. Uses PyMuPDF `get_text()` on detected schedule pages, calls LLM via `ollama.Client` with **function calling** (`EXTRACT_TOOL`). Supports `--model`, `--base-url`, `--debug`, `--profile` flags. Outputs JSON files to `--out-dir` (default `./out/`).

### `scripts/` scripts
- **`generate_synthetic_data.py`** — Generates synthetic examples without PDFs. Uses `SyllabusGenerator` from `schoolio.datagen`. A decision tree varies course type, schedule format, date style, item density, and quirks. Appends a `scenario` field for traceability. Flags: `-n/--count`, `--workers`, `--rpm`, `--easy/--medium/--hard`, `--test`.
- **`review_data.py`** — Interactive CLI to approve/flag/skip generated examples. Optionally uses a teacher model (OpenAI SDK) for AI-assisted review after a manual seed set.
- **`split_data.py`** — Deterministic 80/20 train/test split with configurable ratio and seed.
- **`finetune.py`** — QLoRA via Unsloth + TRL SFTTrainer. Defaults to `unsloth/granite-4.0-350m-unsloth-bnb-4bit`. Passes `EXTRACT_TOOL` to `apply_chat_template` so the model trains on function-calling format. Auto-splits 10% eval from training data if no `--eval-data` provided.
- **`evaluate.py`** — Runs inference via Ollama using **function calling**, matches predicted items to ground truth by `(due_date, type)` key, computes per-example and corpus-level precision/recall/F1 and name similarity. Supports both old (JSON content) and new (tool_calls) JSONL ground-truth formats.
- **`export_to_ollama.py`** — Merges LoRA adapter, converts to GGUF via Docker or Unsloth, creates Ollama model.

## Key Details

- All LLM extraction uses **function calling** (`EXTRACT_TOOL` in `schoolio/schedule_detection.py`) — not JSON mode. This is more reliable on small models.
- `extract.py` uses `ollama.Client` (Ollama Python SDK); fine-tuning/generation scripts use `openai.OpenAI` (works with Ollama, Groq, OpenAI, etc.).
- Schedule detection selects the single best continuous run of pages with the highest total date count.
- Input PDFs go in `input_pdfs/`, extraction outputs go to `out/`.
- Unsloth fine-tuning requires Linux or WSL with a CUDA GPU. All other steps work on any OS.

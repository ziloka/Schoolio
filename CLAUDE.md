# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Experimental project for extracting structured assignment data (name, due date, type) from course syllabus PDFs, with a fine-tuning pipeline to train a small local model (Granite 4.0 Nano) on teacher-generated examples.

**Extraction pipeline:**
- **`extract.py`** — Text-based extraction. Detects schedule pages via PyMuPDF, sends text to an LLM via OpenAI-compatible API for structured JSON output.

**Fine-tuning pipeline** (`finetuning/`):
1. `generate_training_data.py` — Uses a large teacher model (e.g. Groq llama-3.3-70b) to label real PDFs → `training_data.jsonl`
1b. `generate_synthetic_data.py` — Generates synthetic schedule text + labels using a decision tree for diversity; parallelized with ThreadPoolExecutor → `synthetic_data.jsonl`
2. `review_data.py` — Manual review UI: approve/flag examples → `training_data_approved.jsonl`
3. `split_data.py` — Splits approved data into `train_data.jsonl` / `test_data.jsonl`
4. `finetune.py` — QLoRA fine-tuning via Unsloth (default: Granite 4.0 Nano)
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
# 1a. Generate training data from real PDFs (reads finetuning/.env for API config)
python finetuning/generate_training_data.py
python finetuning/generate_training_data.py --test-split 0.2

# 1b. Generate synthetic training data (no PDFs needed, parallel API calls)
python finetuning/generate_synthetic_data.py --n 200
python finetuning/generate_synthetic_data.py --n 200 --workers 8   # more parallelism
python finetuning/generate_synthetic_data.py --n 50 --append       # add to existing file

# 2. Review and approve examples
python finetuning/review_data.py

# 3. Split approved data (if not using --test-split above)
python finetuning/split_data.py

# 4. Fine-tune (Linux/WSL only — Unsloth requires CUDA)
python finetuning/finetune.py
python finetuning/finetune.py --base-model ibm-granite/granite-4.0-nano-instruct
python finetuning/finetune.py --eval-data finetuning/test_data.jsonl

# 5. Evaluate — reads LLM_MODEL/LLM_BASE_URL from finetuning/.env (or root .env)
python finetuning/evaluate.py                                    # uses $LLM_MODEL
python finetuning/evaluate.py --model granite4:350m              # baseline
python finetuning/evaluate.py --model syllabus-extractor         # fine-tuned
python finetuning/evaluate.py --model granite4:350m --verbose    # per-example details

# 6. Export to Ollama
python finetuning/export_to_ollama.py --name syllabus-extractor
```

Docker:
```bash
docker build -f Dockerfile -t ocr-app .
```

## Architecture

### Root
- **`schedule_detection.py`** — Shared module for finding schedule pages. Contains keyword/date regex patterns, `find_schedule_pages()` (picks best continuous run of pages by date density), `extract_schedule_text()`, `find_schedule_keyword_y()`, `save_debug_pages()`. Defines `GradedItem` and `GradedItemType` Pydantic models.
- **`extract.py`** — Text-based pipeline. Uses PyMuPDF `get_text()` on detected schedule pages, calls LLM via `ollama.Client` for structured JSON extraction. Supports `--model`, `--base-url`, `--debug`, `--profile` flags. Outputs JSON files to `--out-dir` (default `./out/`).

### `finetuning/`
- **`generate_training_data.py`** — Uses OpenAI SDK (works with Ollama, Groq, OpenAI). Generates `(schedule_text → JSON items)` examples from real PDFs. Supports `--test-split` to output separate train/test files.
- **`generate_synthetic_data.py`** — Generates synthetic examples without PDFs. A decision tree varies course type, schedule format, date style, item density, and quirks. Teacher model generates both the schedule text and ground-truth JSON in one call. Parallelized with `ThreadPoolExecutor`. Appends a `scenario` field for traceability.
- **`review_data.py`** — Interactive CLI to approve/flag/skip generated examples.
- **`split_data.py`** — Deterministic 80/20 train/test split with configurable ratio and seed.
- **`finetune.py`** — QLoRA via Unsloth + TRL SFTTrainer. Defaults to `ibm-granite/granite-4.0-nano-instruct`. Uses `target_modules="all-linear"` for architecture compatibility. Auto-splits 10% eval from training data if no `--eval-data` provided. Saves best checkpoint by eval loss.
- **`evaluate.py`** — Runs inference via Ollama, matches predicted items to ground truth by `(due_date, type)` key, computes per-example and corpus-level precision/recall/F1 and name similarity. Supports `--verbose` and `--output` flags.
- **`export_to_ollama.py`** — Merges LoRA adapter, converts to GGUF via Unsloth, creates Ollama model with extraction system prompt.

## Key Details

- `extract.py` uses `ollama.Client` (Ollama Python SDK); fine-tuning scripts use `openai.OpenAI` (OpenAI SDK, works with any compatible backend).
- `generate_training_data.py` uses `response_format={"type": "json_object"}` — broadly supported across providers. The system prompt enforces the schema.
- Schedule detection selects the single best continuous run of pages with the highest total date count.
- Input PDFs go in `input_pdfs/`, extraction outputs go to `out/`.
- Unsloth fine-tuning requires Linux or WSL with a CUDA GPU. The evaluation and data generation steps work on any OS.
- `GradedItemType` enum constrains `type` to: `assignment`, `quiz`, `exam`, `lab`, `project`, `homework`.

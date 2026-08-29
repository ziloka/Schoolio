# AGENTS.md

Guidance for AI agents in this repo. `CLAUDE.md` has a longer walkthrough; `scripts/README.md` is the full fine-tuning guide (Colab/WSL/GPU-rental workflows). Trust code over docs where they conflict.

## What this is

Five independent pipelines sharing a small library. **Only the sync pipeline with `--skip-scrape` is fully tested and expected to work.** The other features are proofs-of-concept that may need debugging.

- **Online Sync** (`schoolio/sync/`) — **WORKING.** Drop PDFs, XLSX, DOCX, TXT, or CSV files into `synced_syllabi/`, run `uv run python -m schoolio.sync.main --skip-scrape`. Files are **grouped by course code** (inferred from filename or first 500 chars of content). All files in a group are concatenated and sent to the LLM in one call, so syllabus PDFs + weekly programs + xlsx schedules are cross-referenced together. Parses via OpenAI-compatible API, then pushes fixed events to Google Calendar and due dates to Google Tasks. The `--skip-scrape` path is the only well-tested flow.
- **Extraction** — `extract.py` + `schoolio/schedule_detection.py`: detects schedule pages in syllabus files, then extracts `{name, due_date, type, course_code}` items and writes to `out/*.json`. Two backends: an LLM via function calling (default, needs API key), or a **local TinyGrad model** (`--local`, fully offline). Supports PDF, XLSX, DOCX, TXT, CSV. Works but less battle-tested than the sync parser.
- **Local Extractor** (`schoolio/local_extractor.py`) — a tiny (3.3M param, ~11 MB) encoder-only transformer built and trained **entirely in TinyGrad**. Tokenized with tiktoken's GPT-2 BPE (`r50k_base`), trained on a mix of synthetic syllabi and **API-distilled labels from real PDFs** (`--distill`). Runs fully offline via `extract.py --local`. This is the "local-first" privacy option.
- **Fine-tuning** — `scripts/*` + `schoolio/datagen/`: teacher model generates synthetic syllabus data, human review, QLoRA fine-tune of Granite 4.0 Nano (Unsloth), evaluation, export to Ollama. Experimental, requires Linux/CUDA.
- **Blackboard Scraper** (`schoolio/sync/scraper.py`) — **NOT FULLY WORKING.** The interactive scraper is a best-effort attempt. Blackboard Ultra DOM varies by institution; course/syllabus detection may fail. This is a TODO item.

Phase plan + target metrics (corpus recall/precision ≥ 0.90, name similarity ≥ 0.85): `ROADMAP.md`.

## Setup

- Python `>=3.11, <3.14` (`.python-version` pins 3.11.5), managed with **uv** — use `uv sync --locked` / `uv add`, not pip.
- Two env files (both gitignored; template in `.env.example`):
  - root `.env` — `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL` for `extract.py` and sync pipeline.
  - `scripts/.env` — teacher model for generate/review/evaluate. Scripts load `scripts/.env` first, then root `.env` as fallback.
- Default base URL is `https://openrouter.ai/api/v1` (OpenRouter for extraction). Ollama/Groq/OpenAI all work by changing `LLM_BASE_URL`.
- Sync requires `playwright install chromium` after `uv sync` to download the browser binary.
- The local extractor needs `tinygrad`, `tiktoken`, and `numpy` (already in `pyproject.toml`). It needs **no** API key and **no** `.env` for inference — only `--distill` data prep uses the API.
- **No compiled C toolchain needed.** Training/inference run on CPU via TinyGrad; the weights are saved as `npz` (numpy), not safetensors, so the `clang` step is unnecessary.

## Commands

```bash
python extract.py [path/to/file] [--model ...] [--base-url ...] [--api-key ...] [--debug] [--profile] [--out-dir ./out]
python extract.py [path/to/file] --local   # fully offline TinyGrad model, no API key needed
```

### Local Extractor pipeline

The local model is a ~3.3M-param encoder-only transformer in `schoolio/local_extractor.py`, trained end-to-end in TinyGrad. Full pipeline:

```bash
# 1. Build tokenized training data (combines synthetic + API-distilled real PDFs)
uv run python scripts/prepare_extraction_data.py --distill --workers 8 --augment 3 --output data/training_mixed/

# 2. Train the model (~4 min for 12 epochs on CPU; TinyJit-compiled)
uv run python scripts/train_local_extractor.py --data-dir data/training_mixed/ --epochs 12

# 3. Extract offline — no .env, no API key
uv run python extract.py --local "input_pdfs/EGS+4034+Syllabus+Fall+25.pdf"
```

Data-prep options (`scripts/prepare_extraction_data.py`):
- `--input data/synthetic_data.jsonl` — tokenize the 200 committed synthetic syllabi.
- `--augment N` — cheap programmatic variants per example (noise lines, swapped rows, extra columns). No API.
- `--distill --pdf-dir input_pdfs` — run the API model over **real** PDFs to produce labeled spans (`--workers` parallelizes). This is what makes the model handle messy real-world PDFs.
- `--output DIR` — writes `tokens.npy`, `labels.npy`, `info.json`. Input/validation split is 90/10.

Training options (`scripts/train_local_extractor.py`): `--dim`, `--layers`, `--heads`, `--lr`, `--batch-size`, `--epochs`, `--pos-weight` (removed — uses plain BCE now). Model weights save to `schoolio/local_extractor_weights.npz` (gitignored). val precision/recall/F1 prints per epoch.

Programmatic use:

```python
from schoolio.local_extractor import LocalExtractor

extractor = LocalExtractor()
extractor.load("schoolio/local_extractor_weights.npz")
items = extractor.extract(schedule_text)   # -> list[GradedItem]
```

Known limitations of the local model:
- Only reads the first 512 tokens of extracted schedule text (max seq len, an architecture constant). Longer schedules get truncated.
- Date/type detection in post-processing is regex-based (`_detect_dates`, `_detect_type`, `_TYPE_KEYWORDS`) — heuristics, not learned fields.
- Name cleanup is heuristic; header rows like `"Date Week 1 09 July"` can leak through as items.
- `course_code` comes from a regex on kept lines (`_extract_course_code`); often empty on messy PDFs.
- Lecture-only topic tables (no due dates, e.g. `PHY3063`) correctly return 0 items.

Fine-tuning pipeline, run in order:

1. `python scripts/generate_synthetic_data.py -n 200` (dry run: `-n 5 --test`)
2. `python scripts/review_data.py`
3. `python scripts/split_data.py`
4. `python scripts/finetune.py` — **GPU required (Linux/WSL + CUDA)**
5. `python scripts/evaluate.py [--model syllabus-extractor]`
6. `python scripts/export_to_ollama.py` — GPU required (adapter merge)

Docker: `docker build -f Dockerfile -t ocr-app .`

### Benchmarking

Two scripts for measuring extraction quality against a held-out test set.

**`scripts/benchmark_extractors.py`** — compares the local TinyGrad model vs the API-based extractor side-by-side on the same test set. Reports per-example and corpus precision/recall/F1, name similarity, and latency.

```bash
# Build a test set from input_pdfs/ using the API model (needs LLM_API_KEY)
uv run python scripts/benchmark_extractors.py --build-test-set

# Run both extractors on the existing test set
uv run python scripts/benchmark_extractors.py

# Run only one side
uv run python scripts/benchmark_extractors.py --local-only   # no API key needed
uv run python scripts/benchmark_extractors.py --api-only

# See missed/extra items per example, save results
uv run python scripts/benchmark_extractors.py --verbose --output results.json
```

Flags: `--build-test-set`, `--local-only`, `--api-only`, `--verbose`/`-v`, `--output`, `--test-file`, `--model`, `--base-url`, `--api-key`. Ground truth is generated by the API model itself — use for regression, not absolute accuracy.

**`scripts/evaluate.py`** — evaluates an Ollama-hosted model (typically a fine-tuned Granite 4.0) against `scripts/test_data.jsonl`.

```bash
# Baseline
python scripts/evaluate.py --model granite4:350m

# Fine-tuned
python scripts/evaluate.py --model syllabus-extractor

# Per-example detail
python scripts/evaluate.py --model syllabus-extractor --verbose
```

Flags: `--model`, `--base-url`, `--file`, `--verbose`/`-v`, `--output`. Loads `scripts/.env` (falls back to root `.env`) for `LLM_MODEL`/`LLM_BASE_URL`.

### Online Sync

```bash
uv run python -m schoolio.sync.main                              # full pipeline
uv run python -m schoolio.sync.main --skip-scrape                 # reuse previously downloaded files
uv run python -m schoolio.sync.main --skip-parse                  # reuse previously parsed items.json
uv run python -m schoolio.sync.main --skip-sync                   # extract only, no Google push
uv run python -m schoolio.sync.main --semester "Fall 2026"        # override auto-detected semester
uv run python -m schoolio.sync.main --skip-scrape --aggressive    # second LLM pass to catch missed items
```

Sync requires `credentials.json` from Google Cloud (Calendar + Tasks APIs enabled). On first run, it starts a local OAuth flow and saves `token.json`. Both files are gitignored.

Calendar events go to a dedicated "Schoolio" calendar (created automatically) instead of your primary calendar — delete it from Google Calendar UI to wipe all events.

## Conventions that matter

- **Function calling, never JSON mode.** All extraction goes through `EXTRACT_TOOL` in `schoolio/schedule_detection.py`. `finetune.py` bakes the tool into the chat template and `evaluate.py` parses both old (JSON content) and new (`tool_calls`) ground-truth formats — don't switch to JSON mode.
- `GradedItem` (`schoolio/schedule_detection.py`) is the shared schema: `name`, `due_date` (MM/DD), `type`, `course_code`.
- `extract.py` and `schoolio/sync/parser.py` use the `openai` SDK (works with OpenRouter/Ollama/Groq/OpenAI); the datagen/review scripts also use `openai` SDK. Keep each layer on its own SDK.
- Schedule detection (`find_schedule_pages`) picks the single best continuous run of pages by total date count — one run per PDF, not all matching pages. Falls back to full document text if no schedule pages are found.
- The scraper (`schoolio/sync/scraper.py`) is fully interactive — no hardcoded CSS selectors. It guides the user through clicking courses and captures downloads automatically. Sessions are persisted in `blackboard_state.json` (gitignored).
- **Local extractor ≠ function calling.** `schoolio/local_extractor.py` is a bespoke encoder-only model (token `sigmoid` head → per-line probabilities) plus regex post-processing (`postprocess_lines`). It does **not** use `EXTRACT_TOOL` — do not try to route it through the datagen/finetune path. It shares only the `GradedItem` schema.
- **Prefer Pydantic models over dicts for structured data.** All API bodies, return types, and internal data structures should be strongly typed Pydantic `BaseModel` subclasses. This gives runtime validation, IDE autocompletion, and catches structural bugs at the boundary. Use `.model_dump()` to serialize at the API boundary, not scattered dict literals. See `schoolio/sync/models.py` for examples.
- **Parse → validate → typed at every boundary.** The moment you receive a `dict` or `Any` (JSON parse, LLM response, Google API response), immediately call `SomeModel.model_validate(data)`. Never pass raw dicts or `Any` downstream.
- **No `cast()`.** Use `model_validate()` for structured data, or `isinstance()` checks for library types. `cast()` is a type-level lie with no runtime validation.
- **No bare dict return types.** Every function that returns structured data uses a Pydantic `BaseModel`. `dict[str, int]` with magic keys is banned — use a model with named fields.
- **No ambiguous tuples.** If a tuple has 3+ elements where ordering matters (e.g. `(matched, extra, missed)`), create a named model instead. Use `list[tuple[A, B]]` only when the meaning of each position is immediately obvious — otherwise use a `MatchedPair(A, B)` model.

## Gotchas

- **No test suite exists.** Verify by running entrypoints: `generate_synthetic_data.py -n 5 --test`, `extract.py <pdf> --debug`, or importing `schoolio`. Lint/typecheck with `uv run ruff check .` and `uv run mypy .`.
- **Steps 4 and 6 of fine-tuning do not run on this Windows host** (Unsloth requires Linux/CUDA). Use Colab, WSL2, or a rented GPU — workflows in `scripts/README.md`. Free Colab sessions wipe files after ~1–2 h; save checkpoints to Drive.
- Before fine-tuning: `pip install mamba_ssm causal_conv1d`. Without them Granite 4.0 uses 5–8× more VRAM (symptom: "Falling back to the naive implementation" warning).
- Generated artifacts land in `scripts/` (`synthetic_data.jsonl` → `synthetic_data_approved.jsonl` → `train_data.jsonl` / `test_data.jsonl`); `out/`, `.env`, `.venv/` are gitignored.
- `input_pdfs/` contains committed real syllabi — good fixtures for detection/parsing work. `data/synthetic_data.jsonl` is a stale committed snapshot, not live output.
- `ROADMAP.md`'s file list is partly stale (e.g. it references a deleted `scripts/generate_training_data.py`).
- **Sync module** requires `playwright install chromium` after `uv sync`. The scraper pauses for manual SSO login — wait for the browser prompt, then follow the interactive prompts. Course navigation is guided; no CSS selectors are needed.
- The `extract.py` and `sync/parser.py` pre-checks validate that `LLM_API_KEY` is set before making any API calls. If you get a 401 from OpenRouter, check that your key has no surrounding quotes in `.env`.
- **Local extractor artifacts are gitignored:** `schoolio/local_extractor_weights.npz` (model), `data/training*/` (training arrays). `extract.py --local` errors if the weights file is missing — train first.
- `--distill` makes real API calls (one per PDF, ~50 for `input_pdfs/`) and requires a valid `.env` with `LLM_API_KEY`. Keep `--workers` modest to avoid OpenRouter rate limits.
- The local model's threshold is adaptive (line max-prob × 0.45, floor 0.12), so the `threshold` constructor arg is only a starting point — don't tune it to fix extraction quality, tune the data/model instead.
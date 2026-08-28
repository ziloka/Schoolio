# AGENTS.md

Guidance for AI agents in this repo. `CLAUDE.md` has a longer walkthrough; `scripts/README.md` is the full fine-tuning guide (Colab/WSL/GPU-rental workflows). Trust code over docs where they conflict.

## What this is

Four independent pipelines sharing a small library. **Only the sync pipeline with `--skip-scrape` is fully tested and expected to work.** The other features are proofs-of-concept that may need debugging.

- **Online Sync** (`schoolio/sync/`) — **WORKING.** Drop PDFs, XLSX, DOCX, TXT, or CSV files into `synced_syllabi/`, run `uv run python -m schoolio.sync.main --skip-scrape`. Files are **grouped by course code** (inferred from filename or first 500 chars of content). All files in a group are concatenated and sent to the LLM in one call, so syllabus PDFs + weekly programs + xlsx schedules are cross-referenced together. Parses via OpenAI-compatible API, then pushes fixed events to Google Calendar and due dates to Google Tasks. The `--skip-scrape` path is the only well-tested flow.
- **Extraction** — `extract.py` + `schoolio/schedule_detection.py`: detects schedule pages in syllabus files, an LLM extracts `{name, due_date, type, course_code}` items via function calling, results go to `out/*.json`. Supports PDF, XLSX, DOCX, TXT, CSV. Works but less battle-tested than the sync parser.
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

## Commands

```bash
python extract.py [path/to/file] [--model ...] [--base-url ...] [--api-key ...] [--debug] [--profile] [--out-dir ./out]
```

Fine-tuning pipeline, run in order:

1. `python scripts/generate_synthetic_data.py -n 200` (dry run: `-n 5 --test`)
2. `python scripts/review_data.py`
3. `python scripts/split_data.py`
4. `python scripts/finetune.py` — **GPU required (Linux/WSL + CUDA)**
5. `python scripts/evaluate.py [--model syllabus-extractor]`
6. `python scripts/export_to_ollama.py` — GPU required (adapter merge)

Docker: `docker build -f Dockerfile -t ocr-app .`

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

## Gotchas

- **No test suite, linter, or typechecker exists.** Verify by running entrypoints: `generate_synthetic_data.py -n 5 --test`, `extract.py <pdf> --debug`, or importing `schoolio`.
- **Steps 4 and 6 of fine-tuning do not run on this Windows host** (Unsloth requires Linux/CUDA). Use Colab, WSL2, or a rented GPU — workflows in `scripts/README.md`. Free Colab sessions wipe files after ~1–2 h; save checkpoints to Drive.
- Before fine-tuning: `pip install mamba_ssm causal_conv1d`. Without them Granite 4.0 uses 5–8× more VRAM (symptom: "Falling back to the naive implementation" warning).
- Generated artifacts land in `scripts/` (`synthetic_data.jsonl` → `synthetic_data_approved.jsonl` → `train_data.jsonl` / `test_data.jsonl`); `out/`, `.env`, `.venv/` are gitignored.
- `input_pdfs/` contains committed real syllabi — good fixtures for detection/parsing work. `data/synthetic_data.jsonl` is a stale committed snapshot, not live output.
- `ROADMAP.md`'s file list is partly stale (e.g. it references a deleted `scripts/generate_training_data.py`).
- **Sync module** requires `playwright install chromium` after `uv sync`. The scraper pauses for manual SSO login — wait for the browser prompt, then follow the interactive prompts. Course navigation is guided; no CSS selectors are needed.
- The `extract.py` and `sync/parser.py` pre-checks validate that `LLM_API_KEY` is set before making any API calls. If you get a 401 from OpenRouter, check that your key has no surrounding quotes in `.env`.
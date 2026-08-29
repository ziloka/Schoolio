# Syllabus Schedule Extractor

Extract graded assignments, quizzes, exams, labs, discussions, and more from course syllabus PDFs — then push them to Google Calendar and Google Tasks.

## Quick Start

```bash
uv sync --locked
cp .env.example .env         # then edit .env with your API key
python extract.py             # process all PDFs in input_pdfs/
```

## Credential Setup

### 1. LLM API (required)

The extraction uses an LLM via function calling. The default is **OpenRouter** — a unified API that gives you access to many models with a single key.

- Go to [openrouter.ai/keys](https://openrouter.ai/keys)
- Create an account and generate an API key (`sk-or-v1-...`)
- Pick a model from [openrouter.ai/models](https://openrouter.ai/models):
  - `google/gemini-2.5-flash` — ~$0.15/M tokens, strong on extraction (default)
  - `openai/gpt-4o-mini` — ~$0.15/M tokens, very reliable
  - `anthropic/claude-3.5-haiku` — fast, strong
- Set `LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL` in `.env`

**Alternatives** — any OpenAI-compatible API works:

```bash
# Ollama (local, free)
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=llama3.2:3b

# Groq (free tier available)
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_API_KEY=gsk_your_key
LLM_MODEL=llama-3.3-70b-versatile
```

### Fully offline / no API key: local TinyGrad model

**No API key needed, nothing ever leaves your machine.** A ~3.3M-param encoder-only transformer (trained in TinyGrad, ~11 MB weights) reads the schedule text and extracts items directly:

```bash
# 1. Build training data (synthetic + API-distilled real PDFs; --distill needs .env)
uv run python scripts/prepare_extraction_data.py --distill --workers 8 --augment 3 --output data/training_mixed/

# 2. Train (CPU, ~4 min; TinyJit-compiled)
uv run python scripts/train_local_extractor.py --data-dir data/training_mixed/ --epochs 12

# 3. Extract offline
python extract.py --local "input_pdfs/EGS+4034+Syllabus+Fall+25.pdf"
```

The weights live at `schoolio/local_extractor_weights.npz` (gitignored). If it's missing, `extract.py --local` tells you to train first. See `AGENTS.md` → "Local Extractor pipeline" for full options and known limitations.

### 2. Google API (optional — only for syncing to Calendar/Tasks)

If you want to push extracted due dates to Google Calendar and Google Tasks:

1. Go to [console.cloud.google.com](https://console.cloud.google.com)
2. Use the top-left menu bar (☰) → **"APIs & Services"** → **"Enabled APIs & services"**
3. Click **"+ ENABLE APIS AND SERVICES"** at the top
4. Search for **"Google Calendar API"** → click it → click **"ENABLE"**
   - Repeat for **"Google Tasks API"**
5. Go back to **"APIs & Services"** → **"OAuth consent screen"**
   - User type: **"External"** (or **"Internal"** if you have a Workspace org)
   - App name: `Schoolio Sync`
   - Fill in your email and save
6. Use the menu bar (☰) → **"Google Auth Platform"** → **"Clients"**
   (or **"APIs & Services"** → **"Credentials"**)
7. Click **"+ Create Client"** (or **"Create Credentials"** → **"OAuth client ID"**)
   - Application type: **"Desktop app"**
   - Name: `Schoolio Sync`
8. Click **"Create"**. On the confirmation popup, click **"Download JSON"**
9. Rename the downloaded file to `credentials.json` and place it in the project root
10. On first run of `python -m schoolio.sync.main`, a browser will open for OAuth consent. Complete it once.
    - A `token.json` is saved automatically for subsequent runs.

### 3. Blackboard URL (optional — only for auto-scraping)

The scraper needs your institution's Blackboard Ultra URL. Common patterns:

```
https://{school}.blackboard.com/ultra/
https://{school}.bbhosted.com/ultra/
```

Set `BLACKBOARD_URL` in `.env`. The scraper opens a browser — you log in manually (SSO + Duo), then it guides you through course navigation.

## Usage

### Extract from PDFs

```bash
# Process all PDFs in input_pdfs/
python extract.py

# Single file
python extract.py syllabus.pdf

# Debug mode (saves annotated images + log)
python extract.py --debug

# Override model/key
python extract.py --model google/gemini-2.5-flash --api-key sk-or-v1-...

# Use the local TinyGrad model (offline, no API key / no .env needed)
python extract.py --local syllabus.pdf
```

Output goes to `out/` as JSON files (one per PDF). Each item has the schema:
`{name, due_date, type, course_code}`.

### Full sync pipeline (scrape → extract → push to Google)

```bash
uv run python -m schoolio.sync.main                        # full pipeline
uv run python -m schoolio.sync.main --skip-scrape           # reuse existing PDFs
uv run python -m schoolio.sync.main --skip-parse            # reuse existing items.json
uv run python -m schoolio.sync.main --skip-sync             # extract only, no Google push
uv run python -m schoolio.sync.main --skip-scrape --skip-parse --skip-sync  # dry run
uv run python -m schoolio.sync.main --semester "Fall 2026"  # override auto-detected semester
```

### Sync flags

| Flag | What it does |
|------|-------------|
| `--skip-scrape` | Don't open Blackboard; use PDFs already in `synced_syllabi/` |
| `--skip-parse` | Don't call the LLM; reuse existing `items.json` |
| `--skip-sync` | Don't push to Google Calendar/Tasks; just scrape + parse |
| `--verbose` / `-v` | Enable debug logging |
| `--semester` | Override semester label (e.g. `"Spring 2026"`) |

## Benchmarking

Measure extraction quality against a held-out test set. Two scripts available:

**`scripts/benchmark_extractors.py`** — compares the local TinyGrad model vs the API-based extractor side-by-side.

```bash
# Build a test set from input_pdfs/ (needs LLM_API_KEY)
uv run python scripts/benchmark_extractors.py --build-test-set

# Run both extractors
uv run python scripts/benchmark_extractors.py

# Run only one side
uv run python scripts/benchmark_extractors.py --local-only
uv run python scripts/benchmark_extractors.py --api-only

# Verbose output with missed/extra items
uv run python scripts/benchmark_extractors.py --verbose --output results.json
```

**`scripts/evaluate.py`** — evaluates an Ollama-hosted model (e.g. a fine-tuned Granite 4.0).

```bash
python scripts/evaluate.py --model syllabus-extractor
python scripts/evaluate.py --model granite4:350m --verbose
```

Creates `scripts/test_data.jsonl` via `--build-test-set` or `python scripts/split_data.py`.

## How it works

1. **Schedule detection** (`schoolio/schedule_detection.py`) — Scans PDF pages for schedule keywords ("schedule", "course calendar", etc.) combined with date patterns. Finds all continuous runs of schedule pages and picks the run with the most dates. Falls back to full document text if no schedule pages are found.

2. **Extraction** — Passes the full document text (with filename context) to an LLM via **function calling**. The model identifies every graded item including assignments, quizzes, exams, labs, discussion posts, participation, presentations, and more. The `EXTRACT_TOOL` schema constrains the output to `{name, due_date, type, course_code}`. With `--local`, a small TinyGrad transformer predicts which text lines mention graded items, and regex post-processing assembles the `GradedItem` objects — fully offline.

3. **Output** — JSON array of items written to `out/` (standalone) or `synced_syllabi/items.json` (sync pipeline).

4. **Sync** — Pushes items to Google Calendar (exams, quizzes) and Google Tasks (assignments, homework, discussions, etc.) with `COURSE_CODE - Item Name` formatting.

## Prerequisites

- **Playwright browser**: After `uv sync`, run `playwright install chromium` to download the browser binary needed for Blackboard scraping.

## Docker

```bash
docker build -f Dockerfile -t ocr-app .
```
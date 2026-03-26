# Syllabus Schedule Extractor

Extract graded assignments, quizzes, exams, labs, and projects from course syllabus PDFs.

## Setup

Requires Python >=3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked
```

Requires an Ollama server (or any OpenAI-compatible API) running with your chosen model pulled.

## Usage

### Extraction

Detects schedule pages in a PDF, extracts text, and calls an LLM via function calling to return structured items.

```bash
python extract.py                          # default: granite4:350m via local Ollama
python extract.py --model qwen3.5:0.8b     # different model
python extract.py input_pdfs/syllabus.pdf  # single file
python extract.py --debug                  # save annotated debug images + log
```

### Using other API providers

`--base-url` and `--api-key` work with any OpenAI-compatible API:

```bash
# Groq
python extract.py --base-url https://api.groq.com/openai/v1 --api-key gsk_... --model llama-3.3-70b-versatile

# OpenAI
python extract.py --base-url https://api.openai.com/v1 --api-key sk-... --model gpt-4o-mini
```

## How it works

1. **Schedule detection** (`schoolio/schedule_detection.py`) — Scans PDF pages for schedule keywords ("schedule", "course calendar", etc.) combined with date patterns. Finds all continuous runs of schedule pages and picks the run with the most dates.

2. **Extraction** — `PyMuPDF get_text()` → LLM via **function calling** → structured items. The `EXTRACT_TOOL` schema constrains the model output without requiring JSON mode.

3. **Output** — JSON array of `{"name", "due_date", "type"}` objects written to `out/`.

## Docker

```bash
docker build -f Dockerfile -t ocr-app .
```

Default Ollama endpoint: `http://host.docker.internal:11434/v1` (Docker-to-host).

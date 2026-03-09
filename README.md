# Syllabus Schedule Extractor

Extract graded assignments, quizzes, exams, labs, and projects from course syllabus PDFs.

## Setup

Requires Python 3.10 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked
```

Requires an Ollama server (or any OpenAI-compatible API) running with your chosen model pulled.

## Usage

### Text-based extraction

Extracts text from schedule pages and sends to an LLM for structured JSON output.

```bash
python ollama_extract.py                          # default: granite4:350m via Ollama
python ollama_extract.py --model qwen3.5:0.8b     # different model
python ollama_extract.py input_pdfs/syllabus.pdf  # single file
```

### Vision-based extraction (recommended)

Renders schedule pages as images and sends to a vision model for table recognition. Preserves spatial layout that text extraction loses.

```bash
python ollama_vision_extract.py                       # default: glm-ocr via Ollama
python ollama_vision_extract.py --model qwen3-vl:2b   # different vision model
python ollama_vision_extract.py --dpi 150             # lower DPI for faster processing
```

### Using other API providers

Both scripts accept `--base-url` and `--api-key` to work with any OpenAI-compatible API:

```bash

# Gemini API
python ollama_extract.py --base-url https://generativelanguage.googleapis.com/v1beta/openai/ --api-key AI... --model gemini-2.5-flash

# Openrouter
python ollama_extract.py --base-url https://openrouter.ai/api/v1 --api-key sk-... --model google/gemma-3-27b-it:free

# Groq
python ollama_extract.py --base-url https://api.groq.com/openai/v1 --api-key gsk_... --model llama-3.3-70b-versatile

# OpenAI
python ollama_extract.py --base-url https://api.openai.com/v1 --api-key sk-... --model gpt-4o-mini
```

## How it works

1. **Schedule detection** (`schedule_detection.py`) — Scans PDF pages for schedule keywords ("schedule", "course calendar", etc.) combined with date patterns. Finds all continuous runs of schedule pages and picks the run with the most dates.

2. **Extraction** — Either:
   - Text path: `PyMuPDF get_text()` → LLM → JSON array of assignments
   - Vision path: `PyMuPDF get_pixmap()` → render as image → vision model → table output

3. **Output** — JSON array of `{"name", "due_date", "type"}` objects.

## Docker

```bash
docker build -f Dockerfile -t ocr-app .
```

Default Ollama endpoint: `http://host.docker.internal:11434/v1` (Docker-to-host).

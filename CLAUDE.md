# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Experimental project for extracting structured assignment data (name, due date, type) from course syllabus PDFs. Two extraction approaches:

- **Text-based extraction** (`ollama_extract.py`) — Extracts text from schedule pages via PyMuPDF, sends to an LLM for structured JSON output
- **Vision-based extraction** (`ollama_vision_extract.py`) — Renders schedule pages as images, sends to a vision model (e.g., GLM-OCR) for table recognition

Both scripts use the OpenAI-compatible API, so they work with Ollama, Groq, OpenAI, or any compatible backend.

See `TOOL_COMPARISON.md` for detailed trade-offs between OCR/VLM approaches.

## Setup & Commands

Python 3.10.6 required (`>=3.10, <3.11`). Uses **uv** as the package manager.

```bash
uv sync --locked              # Install dependencies

# Text-based extraction (default: granite4:350m via local Ollama)
python ollama_extract.py
python ollama_extract.py --model qwen3.5:0.8b
python ollama_extract.py --base-url https://api.groq.com/openai/v1 --api-key gsk_... --model llama-3.3-70b-versatile

# Vision-based extraction (default: glm-ocr via local Ollama)
python ollama_vision_extract.py
python ollama_vision_extract.py --model glm-ocr
python ollama_vision_extract.py --model qwen3-vl:2b
```

Docker:
```bash
docker build -f Dockerfile -t ocr-app .
```

## Architecture

- **`schedule_detection.py`** — Shared module for finding schedule pages in PDFs. Contains keyword/date regex patterns, `find_schedule_pages()` (picks the best continuous run of pages by date density), `extract_schedule_text()`, and `find_schedule_keyword_y()`.
- **`ollama_extract.py`** — Text-based pipeline. Uses PyMuPDF `get_text()` to extract text from detected schedule pages, sends to an LLM via OpenAI-compatible API for structured JSON extraction. Supports `--model`, `--base-url`, `--api-key` flags.
- **`ollama_vision_extract.py`** — Vision-based pipeline. Renders schedule pages as images (with optional cropping below the schedule keyword), sends to a vision model via OpenAI-compatible API. Supports `--model`, `--base-url`, `--api-key`, `--dpi` flags.

## Key Details

- All scripts use the **OpenAI SDK** with configurable `--base-url` (default: `http://host.docker.internal:11434/v1` for Ollama in Docker).
- Schedule detection selects the single best continuous run of pages with the highest total date count.
- Input PDFs go in `input_pdfs/`, outputs go to stdout.
- The vision script crops "schedule start" pages below the keyword to focus the model on the table content.
- Dev container forwards port 11434 for Ollama.

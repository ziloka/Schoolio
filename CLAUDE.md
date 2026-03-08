# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Experimental document OCR/extraction project comparing three approaches for converting PDFs into structured data (Markdown, HTML, DocTags):

- **IBM Granite-Docling (258M)** - Lightweight single VLM using DocTags markup (primary focus)
- **PaddleOCR/PaddleX** - Modular pipeline with specialized models for detection, OCR, table recognition
- **GLM-OCR** - High-accuracy unified VLM (~0.9B params)

See `TOOL_COMPARISON.md` for detailed trade-offs between approaches.

## Setup & Commands

Python 3.10.6 required (`>=3.10, <3.11`). Uses **uv** as the package manager.

```bash
uv sync --locked              # Install dependencies
python batch.py               # Main batch processing (PDFs → Markdown via Granite-Docling + vLLM)
python pdftable.py            # PaddleOCR table extraction
python granite-docling-ollama.py  # Granite-Docling via local Ollama server
python vllm.py                # vLLM inference test
```

Docker (NVIDIA CUDA 12.8.1 base):
```bash
docker build -f Dockerfile -t ocr-app .
```

## Architecture

- **`batch.py`** - Main script. Loads PDFs from `input_pdfs/`, extracts page images via Docling's `DocumentConverter`, runs batch inference through vLLM with Granite-Docling-258M, outputs `.dt` (raw DocTags) and `.md` (Markdown) files to `out/`.
- **`pdftable.py`** - Alternative approach using PaddleOCR-VL with HuggingFace transformers for table extraction.
- **`granite-docling-ollama.py`** - Alternative inference backend using a local Ollama server (`host.docker.internal:11434`) instead of vLLM.
- **`vllm.py`** - Standalone vLLM test script.

## Key Details

- GPU required (CUDA 12.8.1). Dev container and Dockerfile both configured for GPU passthrough.
- PaddlePaddle GPU packages use a custom index: `https://www.paddlepaddle.org.cn/packages/stable/cu126/`
- Input PDFs go in `input_pdfs/`, outputs go in `out/`.
- The Ollama script connects to `http://host.docker.internal:11434` (for Docker-to-host communication).
- Dev container forwards port 11434 for Ollama.

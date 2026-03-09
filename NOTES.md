Gemini Flash Lite (currently gemini-2.5-flash-latest) is good (input $0.10 / output $0.40) per 1M tokens
    - this is fast & accurate

## Vision models for table extraction (via Ollama)

| Model | Params | Notes |
|---|---|---|
| glm-ocr | 0.9B | #1 on OmniDocBench, purpose-built for docs/tables. Task prefixes: `Text Recognition:`, `Table Recognition:`, `Figure Recognition:` |
| granite3.2-vision | 2B | IBM doc-understanding VLM for tables, charts, infographics |
| ocrflux | 3B | Fine-tuned from Qwen2.5-VL-3B, handles cross-page tables |
| minicpm-v | 4B | On-device multimodal, fits 6GB VRAM with quantization |
| internvl2.5 | 4B | OCR + reasoning |
| llama3.2-vision | 11B | Most capable, heaviest |

## Text model benchmarks (deprecated — vision approach preferred)

These used the old per-model scripts (now replaced by `ollama_extract.py --model`):
- qwen3.5:0.8b — 38.8s
- granite4:350m — 1m19s
- qwen3-vl:2b — 17m54s
- smollm2:135m — 8m25s (didn't finish)

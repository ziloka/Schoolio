# GPU Tuning Guide

## Ollama Server Settings

Start Ollama with these environment variables:

```bash
OLLAMA_FLASH_ATTENTION=1 OLLAMA_KEEP_ALIVE=-1 ollama serve
```

| Variable | Value | Why |
|---|---|---|
| `OLLAMA_FLASH_ATTENTION` | `1` | Uses flash attention — faster inference, lower VRAM per token |
| `OLLAMA_KEEP_ALIVE` | `-1` | Keeps models loaded in VRAM between calls (no reload delay between PDFs) |

With 6 GB VRAM, avoid `OLLAMA_NUM_PARALLEL=2` — running two models simultaneously will OOM. Stick with sequential processing.

## Script Settings (granite-docling-ollama.py)

### Ollama request options

Set per-call in `extract_otsl()` and `extract_assignments()`:

| Option | Value | Notes |
|---|---|---|
| `num_gpu` | `99` | Offload all model layers to GPU |
| `num_batch` | `1024` | Batch size for prompt eval. Default is 512. Don't go higher on 6 GB |
| `num_ctx` | `8192` | Context window for VLM. Increase only if tables are getting truncated |

### YOLO

| Setting | Value | Notes |
|---|---|---|
| `YOLO_MAX_DIM` | `1920` | Max image dimension before resize. YOLO11n is small (~6 MB), safe at this size |
| `device` | `cuda` | Explicit GPU. Falls back to `cpu` if CUDA unavailable |

## VRAM Budget (approximate)

| Component | VRAM Usage |
|---|---|
| Granite-Docling 258M (VLM) | ~0.5 GB |
| Granite4 350M (LLM) | ~0.7 GB |
| YOLO11n | ~0.05 GB |
| Ollama overhead + KV cache | ~1–2 GB |
| **Total** | **~2.5–3.5 GB** |

This leaves headroom on 6 GB. The models are small enough that VRAM is not the bottleneck — inference speed is limited by model size, not memory.

## If You Hit OOM Errors

1. Lower `num_batch` to `512` (default)
2. Lower `num_ctx` to `4096`
3. Reduce `YOLO_MAX_DIM` to `1280`
4. Check nothing else is using VRAM: `nvidia-smi`

## If Inference Feels Slow

The models (258M VLM, 350M LLM) are small — they won't saturate a modern GPU. The bottleneck is typically:

1. **Image encoding** in the VLM — more/larger images = slower
2. **Token generation** — autoregressive, inherently sequential
3. **Model loading** — fix with `OLLAMA_KEEP_ALIVE=-1`

To verify GPU is being used, run `nvidia-smi` while the script is processing. You should see `ollama` and `python` processes using VRAM.

## Recommended Settings by GPU Tier

The tables below show tuned settings for common ML GPUs. The current models are small (258M VLM + 350M LLM), so even budget cards handle them fine. The extra VRAM on larger cards lets you increase batch sizes, context windows, and run larger models if you swap them in later.

### Budget Tier (4–6 GB)

| GPU | VRAM | Cards |
|---|---|---|
| GTX 1650 / 1660 | 4–6 GB | |
| RTX 2060 | 6 GB | |
| RTX 3050 | 6 GB | |
| RTX 4050 (Laptop) | 6 GB | |

| Setting | Value | Notes |
|---|---|---|
| `num_batch` | `512` | Default. Don't increase — VRAM is tight |
| `num_ctx` | `4096` | Conservative context window |
| `YOLO_MAX_DIM` | `1280` | Smaller input to save VRAM for Ollama |
| `OLLAMA_NUM_PARALLEL` | `1` | No parallel — can't fit two models at once |
| `OLLAMA_FLASH_ATTENTION` | `1` | Essential at this tier to reduce KV cache size |
| `OLLAMA_KEEP_ALIVE` | `-1` | Avoids costly reload between PDFs |

Can run: Granite-Docling 258M + Granite4 350M (current setup).
Cannot run: Models above ~2B parameters without partial CPU offload.

### Mid Tier (8–12 GB)

| GPU | VRAM | Cards |
|---|---|---|
| RTX 3060 / 3060 Ti | 8–12 GB | |
| RTX 3070 / 3080 | 8–10 GB | |
| RTX 4060 / 4060 Ti | 8–16 GB | |
| RTX 4070 | 12 GB | |
| RTX A4000 | 16 GB | |
| Tesla T4 | 16 GB | Common on cloud (AWS g4dn, GCP) |

| Setting | Value | Notes |
|---|---|---|
| `num_batch` | `2048` | Larger batch for faster prompt eval |
| `num_ctx` | `16384` | Comfortable for multi-page tables |
| `YOLO_MAX_DIM` | `1920` | Full quality detection |
| `OLLAMA_NUM_PARALLEL` | `2` | Can serve two requests concurrently |
| `OLLAMA_FLASH_ATTENTION` | `1` | Still recommended for headroom |
| `OLLAMA_KEEP_ALIVE` | `-1` | Keep models hot |

Can run: Current models + room to swap in larger models (e.g. 1–3B VLMs).
Could also run both Granite-Docling and Granite4 simultaneously with `OLLAMA_NUM_PARALLEL=2`.

### High Tier (16–24 GB)

| GPU | VRAM | Cards |
|---|---|---|
| RTX 3090 / 3090 Ti | 24 GB | |
| RTX 4080 | 16 GB | |
| RTX 4090 | 24 GB | |
| RTX A5000 / A6000 | 24–48 GB | |
| Tesla A10 | 24 GB | Common on cloud (AWS g5) |
| L4 | 24 GB | Common on GCP |

| Setting | Value | Notes |
|---|---|---|
| `num_batch` | `4096` | Max throughput for prompt eval |
| `num_ctx` | `32768` | Large context for very long schedules |
| `YOLO_MAX_DIM` | `2560` | Max detail, VRAM to spare |
| `OLLAMA_NUM_PARALLEL` | `4` | High parallelism |
| `OLLAMA_FLASH_ATTENTION` | `1` | Always recommended |
| `OLLAMA_KEEP_ALIVE` | `-1` | Keep models hot |

Can run: Larger VLMs (7B+) for better accuracy. Consider swapping to a bigger extraction LLM (e.g. Granite 8B, Llama 3 8B) for better JSON output quality. Multiple models can stay loaded in VRAM simultaneously.

### Data Center / Multi-GPU (48–80+ GB)

| GPU | VRAM | Cards |
|---|---|---|
| A100 | 40–80 GB | AWS p4d, GCP a2 |
| H100 | 80 GB | AWS p5, GCP a3 |
| L40S | 48 GB | |
| RTX A6000 Ada | 48 GB | |
| 2x RTX 4090 | 48 GB total | Requires multi-GPU setup |

| Setting | Value | Notes |
|---|---|---|
| `num_batch` | `8192` | Max batch size |
| `num_ctx` | `65536+` | Full document in context if needed |
| `YOLO_MAX_DIM` | `2560` | Diminishing returns above this |
| `OLLAMA_NUM_PARALLEL` | `8` | Full parallel pipeline |
| `OLLAMA_FLASH_ATTENTION` | `1` | Always |
| `OLLAMA_KEEP_ALIVE` | `-1` | Always |

At this tier, consider switching from Ollama to vLLM (see `batch.py`) for continuous batching and higher throughput. vLLM can batch multiple PDF pages through the VLM simultaneously, which Ollama cannot.

Can run: 70B+ models, multiple models loaded simultaneously, true production workloads.

## Scaling Up the Models

With more VRAM, you can swap to more capable models for better accuracy:

| VRAM Available | VLM Option | LLM Option | Expected Quality |
|---|---|---|---|
| 4–6 GB | Granite-Docling 258M | Granite4 350M | Baseline — works for clean tables |
| 8–12 GB | Granite-Docling 258M | Llama 3.2 3B / Granite 3B | Better JSON extraction, handles edge cases |
| 16–24 GB | Qwen2-VL 7B / InternVL2 8B | Llama 3.1 8B / Granite 8B | Significantly better table recognition |
| 48+ GB | Qwen2-VL 72B | Llama 3.1 70B | State-of-the-art, may not need two-stage pipeline |

To swap models, change `DOCLING_MODEL` and `EXTRACT_MODEL` at the top of `granite-docling-ollama.py` and pull them via `ollama pull <model>`.

## Quick Reference: Environment Variables

```bash
# Conservative (4-6 GB) — your current setup
OLLAMA_FLASH_ATTENTION=1 OLLAMA_KEEP_ALIVE=-1 ollama serve

# Mid tier (8-12 GB)
OLLAMA_FLASH_ATTENTION=1 OLLAMA_KEEP_ALIVE=-1 OLLAMA_NUM_PARALLEL=2 ollama serve

# High tier (16-24 GB)
OLLAMA_FLASH_ATTENTION=1 OLLAMA_KEEP_ALIVE=-1 OLLAMA_NUM_PARALLEL=4 ollama serve

# Data center (48+ GB)
OLLAMA_FLASH_ATTENTION=1 OLLAMA_KEEP_ALIVE=-1 OLLAMA_NUM_PARALLEL=8 ollama serve
```

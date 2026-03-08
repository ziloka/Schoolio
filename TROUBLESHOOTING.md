# Troubleshooting Guide

Common errors encountered when running ML inference pipelines, especially with PyTorch, YOLO, and Ollama on NVIDIA GPUs.

## Where to Look First

| What | Where |
|---|---|
| Full exception tracebacks | `out/debug.log` (written every run) |
| GPU status & VRAM usage | `nvidia-smi` or Task Manager > Performance > GPU |
| Ollama model status | `ollama ps` (shows loaded models and GPU/CPU) |
| CUDA / driver version | `nvidia-smi` (top right shows driver + CUDA version) |
| PyTorch CUDA version | `python -c "import torch; print(torch.version.cuda)"` |
| Ollama server logs | `ollama logs` or check terminal where `ollama serve` is running |

## CUDA / cuBLAS Errors

### CUBLAS_STATUS_INVALID_VALUE

```
RuntimeError: CUDA error: CUBLAS_STATUS_INVALID_VALUE when calling cublasSgemm(...)
```

**What it means:** A matrix operation on the GPU received tensor dimensions it can't handle. Common with certain image sizes on specific GPU architectures.

**Causes:**
- Image dimensions that create bad tensor strides for your GPU's compute capability
- PyTorch CUDA version mismatch with the installed NVIDIA driver
- Laptop GPUs (especially RTX 4050/4060 mobile) are more prone to this due to lower compute capability tiers

**Fixes:**
1. The script automatically retries on CPU when this happens — check `out/debug.log` to confirm
2. Reduce `YOLO_MAX_DIM` in `crop_table_region()` (try 1024 or 640)
3. Update PyTorch to match your CUDA version:
   ```bash
   # Check your CUDA version
   nvidia-smi
   # Install matching PyTorch (example for CUDA 12.8)
   pip install torch --index-url https://download.pytorch.org/whl/cu128
   ```
4. Update your NVIDIA driver from [nvidia.com/drivers](https://www.nvidia.com/drivers)

### CUDA out of memory (OOM)

```
RuntimeError: CUDA out of memory. Tried to allocate X MiB
```

**What it means:** The GPU doesn't have enough free VRAM for the operation.

**Causes:**
- Other applications using VRAM (browsers with hardware acceleration, games, other models)
- Batch size or context window too large for your card
- Multiple models loaded simultaneously

**Fixes:**
1. Check what's using VRAM: `nvidia-smi`
2. Close GPU-heavy apps (browsers, Discord, games)
3. Reduce settings in the script:
   - Lower `num_batch` (try `512` or `256`)
   - Lower `num_ctx` (try `4096` or `2048`)
   - Reduce `YOLO_MAX_DIM` (try `1024`)
4. In Ollama, unload idle models: `ollama stop <model-name>`
5. See `GPU_TUNING.md` for per-GPU recommended settings

### CUDA not available

```
WARNING: CUDA not available, YOLO will run on CPU (slow)
```

**What it means:** PyTorch can't find a working CUDA installation.

**Causes:**
- PyTorch installed without CUDA support (CPU-only build)
- NVIDIA driver not installed or too old
- CUDA toolkit version mismatch

**Fixes:**
1. Verify your driver is installed:
   ```bash
   nvidia-smi
   ```
   If this fails, install drivers from [nvidia.com/drivers](https://www.nvidia.com/drivers)

2. Check if PyTorch has CUDA:
   ```bash
   python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, version: {torch.version.cuda}')"
   ```

3. Reinstall PyTorch with CUDA. Match the CUDA version from `nvidia-smi`:
   ```bash
   # CUDA 11.8
   pip install torch --index-url https://download.pytorch.org/whl/cu118
   # CUDA 12.1
   pip install torch --index-url https://download.pytorch.org/whl/cu121
   # CUDA 12.4
   pip install torch --index-url https://download.pytorch.org/whl/cu124
   # CUDA 12.8
   pip install torch --index-url https://download.pytorch.org/whl/cu128
   ```

4. If using uv:
   ```bash
   uv pip install torch --index-url https://download.pytorch.org/whl/cu128
   ```

### CUDA version mismatch

```
The NVIDIA driver on your system is too old (found version XXXX).
```

**What it means:** Your NVIDIA driver doesn't support the CUDA version that PyTorch was built with.

**The compatibility rule:** The driver CUDA version (shown in `nvidia-smi` top right) must be **>=** the PyTorch CUDA version (`torch.version.cuda`).

| Driver CUDA | Compatible PyTorch CUDA versions |
|---|---|
| 12.8 | 12.8, 12.4, 12.1, 11.8, and older |
| 12.4 | 12.4, 12.1, 11.8, and older |
| 12.1 | 12.1, 11.8, and older |
| 11.8 | 11.8 and older |

**Fixes:**
- Either upgrade your NVIDIA driver (usually easiest)
- Or install a PyTorch build for an older CUDA version

## Ollama Errors

### Connection refused

```
ConnectionError: HTTPConnectionPool(host='host.docker.internal', port=11434)
```

**What it means:** The script can't reach the Ollama server.

**Fixes:**
1. Make sure Ollama is running: `ollama serve`
2. If running outside Docker, change `OLLAMA_HOST` in the script:
   ```python
   OLLAMA_HOST = "http://localhost:11434"
   ```
3. If running inside Docker, make sure the container can reach the host:
   - Docker Desktop: `host.docker.internal` should work automatically
   - Linux Docker: use `--network host` or `--add-host=host.docker.internal:host-gateway`

### Model not found

```
ollama._types.ResponseError: model "ibm/granite-docling:258m" not found
```

**Fix:** Pull the model first:
```bash
ollama pull ibm/granite-docling:258m
ollama pull granite4:350m
```

### Ollama using CPU instead of GPU

Run `ollama ps` — if models show `CPU` instead of `GPU`:

1. Check that Ollama was installed with GPU support:
   ```bash
   ollama --version
   ```
2. On Windows, reinstall Ollama from [ollama.com](https://ollama.com) — the installer auto-detects NVIDIA GPUs
3. On Linux, ensure the NVIDIA Container Toolkit is installed if running in Docker
4. Check Ollama logs for CUDA errors: `ollama logs`

### Ollama slow or hanging

**Causes:**
- Model being loaded into memory (first request is slow)
- Swapping between GPU and CPU memory
- Large context window exhausting VRAM

**Fixes:**
1. Keep models loaded: start Ollama with `OLLAMA_KEEP_ALIVE=-1`
2. Check VRAM pressure: `nvidia-smi`
3. Reduce `num_ctx` in the script's `options` dict
4. `ollama ps` will be slow if a model is actively loading — wait for it

## YOLO Errors

### YOLO model download fails

```
HTTPError: 403 Forbidden
```

**Fix:** The YOLO model is downloaded from HuggingFace. If behind a firewall or rate-limited:
1. Manually download from `https://huggingface.co/Armaggheddon/yolo11-document-layout`
2. Place the `.pt` file locally and update the path in the script

### YOLO detects no tables

The script falls back to the full page image when YOLO finds no tables. Check `out/debug.log` for details. Common reasons:

- **Borderless tables** — YOLO struggles with tables that have no visible gridlines. The model was trained primarily on bordered tables.
- **Low confidence** — Tables detected below the `TABLE_CONFIDENCE` threshold (default `0.2`) are rejected. Try lowering it to `0.1` in the script.
- **Image too small** — Very low resolution images may lack detail for detection. Try increasing the render DPI in `page.get_pixmap(dpi=200)`.

Debug images (`out/*_debug_page*.png`) show all YOLO detections with confidence scores and kept/rejected status when `DEBUG=1`.

## PyTorch / Python Errors

### Module not found

```
ModuleNotFoundError: No module named 'ultralytics'
```

**Fix:** Install dependencies:
```bash
uv sync --locked
# or
pip install -r requirements.txt
```

### Protobuf / ONNX version conflicts

```
TypeError: Descriptors cannot be created directly.
```

**Fix:** Version conflicts between protobuf, onnx, and other packages:
```bash
pip install protobuf==3.20.*
```

### Pillow / image format errors

```
PIL.UnidentifiedImageError: cannot identify image file
```

**Causes:**
- Corrupted PDF page rendering
- PyMuPDF version issue

**Fixes:**
1. Update PyMuPDF: `pip install --upgrade pymupdf`
2. Try a different DPI: change `dpi=200` to `dpi=150` in the script

## Driver / Toolkit Compatibility Matrix

Quick reference for matching NVIDIA drivers, CUDA toolkit, and PyTorch versions.

### NVIDIA Driver → CUDA Toolkit

| NVIDIA Driver | Max CUDA Toolkit |
|---|---|
| 570.x | CUDA 12.8 |
| 560.x | CUDA 12.6 |
| 550.x | CUDA 12.4 |
| 545.x | CUDA 12.3 |
| 535.x | CUDA 12.2 |
| 530.x | CUDA 12.1 |
| 525.x | CUDA 12.0 |
| 520.x | CUDA 11.8 |
| 515.x | CUDA 11.7 |

Check your driver version: `nvidia-smi` (top left).

### PyTorch → CUDA Toolkit

| PyTorch | Supported CUDA |
|---|---|
| 2.10.x | 12.8, 12.4, 11.8 |
| 2.5.x | 12.4, 12.1, 11.8 |
| 2.4.x | 12.4, 12.1, 11.8 |
| 2.3.x | 12.1, 11.8 |
| 2.2.x | 12.1, 11.8 |
| 2.1.x | 12.1, 11.8 |
| 2.0.x | 11.8, 11.7 |

Check your PyTorch CUDA: `python -c "import torch; print(torch.version.cuda)"`

### Diagnostic One-Liner

Run this to dump all relevant version info:

```bash
python -c "
import torch
print(f'PyTorch:     {torch.__version__}')
print(f'CUDA avail:  {torch.cuda.is_available()}')
print(f'CUDA ver:    {torch.version.cuda}')
if torch.cuda.is_available():
    print(f'GPU:         {torch.cuda.get_device_name(0)}')
    props = torch.cuda.get_device_properties(0)
    print(f'VRAM:        {props.total_mem / 1024**3:.1f} GB')
    print(f'Compute:     {props.major}.{props.minor}')
"
```

## Still Stuck?

1. Check `out/debug.log` — it has full tracebacks for every error
2. Run with `DEBUG=1` for verbose console output and annotated debug images
3. Open an issue with the output of the diagnostic one-liner above and the relevant section of `out/debug.log`

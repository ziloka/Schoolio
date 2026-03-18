# Fine-tuning Pipeline

Fine-tune a small local model (Granite 4.0 Nano, 350M parameters) to extract graded items from course syllabi, matching the quality of a large teacher model (Llama 70B, GPT-4) while running entirely offline.

---

## Where to Run Each Step

Most steps run fine on your normal machine. Only fine-tuning and export require a GPU.

| Step | Script | GPU required | Where to run |
|---|---|---|---|
| 1a | `generate_training_data.py` | No | Your machine |
| 1b | `generate_synthetic_data.py` | No | Your machine |
| 2 | `review_data.py` | No | Your machine |
| 3 | `split_data.py` | No | Your machine |
| 4 | `finetune.py` | **Yes** | See GPU options below |
| 5 | `export_to_ollama.py` | **Yes** (merge step) | Same place as step 4 |
| 6 | `evaluate.py` | No | Your machine |

---

## GPU Options for Fine-tuning

### VRAM Requirements

Granite 4.0 Nano is a 350M parameter Mamba hybrid model. With the Unsloth pre-quantized weights and the Mamba SSM kernels installed, peak training memory is only **~3.5 GB**. This means:

| GPU | VRAM | Verdict |
|---|---|---|
| RTX 3060 / 4060 (laptop) | **6 GB** | ✅ Should work at default settings |
| RTX 3060 / 4060 Ti | 8–12 GB | ✅ Comfortable |
| T4 (Google Colab free) | 15 GB | ✅ Confirmed working |
| RTX 3090 / 4090, A100 | 24–40 GB | ✅ Plenty of headroom |

> **Important:** Peak memory is only ~3.5 GB *with* the Mamba SSM kernels installed. Without them, PyTorch falls back to a naive implementation and memory usage balloons to 10–27 GB. Always install these before fine-tuning:
> ```bash
> pip install mamba_ssm causal_conv1d
> ```
> If you see the warning *"Falling back to the naive implementation"*, the kernels are missing.

---

### Option A — Google Colab (free, easiest)

Colab gives you a free T4 GPU (15GB VRAM) in a browser. A Granite 4.0 Nano run takes ~3–5 minutes on a free tier.

1. Go to [colab.research.google.com](https://colab.research.google.com)
2. Set runtime to GPU: **Runtime → Change runtime type → T4 GPU**
3. In notebook cells:

```python
# Cell 1 — install dependencies
!pip install unsloth trl transformers datasets mamba_ssm causal_conv1d

# Cell 2 — upload your approved JSONL from your machine
from google.colab import files
uploaded = files.upload()  # opens a file picker, select synthetic_data_approved.jsonl

# Cell 3 — run fine-tuning
!python finetune.py --data synthetic_data_approved.jsonl

# Cell 4 — save to Google Drive before the session ends
from google.colab import drive
drive.mount("/content/drive")
import shutil
shutil.copytree("output", "/content/drive/MyDrive/syllabus-finetuned")
```

**Gotcha:** free Colab sessions disconnect after ~1–2 hours of GPU use and **all files are lost**. Save to Google Drive as shown above, or download the checkpoint immediately after training.

### Option B — Your Own GPU (6 GB+ VRAM)

If you have an NVIDIA GPU with 6 GB or more VRAM, you can run fine-tuning locally via WSL2 on Windows. A 6 GB card (RTX 3060 laptop, RTX 4060) should be sufficient at default settings.

```bash
# In WSL2
pip install unsloth trl transformers datasets mamba_ssm causal_conv1d
python finetuning/finetune.py --data finetuning/synthetic_data_approved.jsonl
```

Make sure you have the [NVIDIA CUDA drivers for WSL](https://developer.nvidia.com/cuda/wsl) installed. The T4 uses fp16; Ampere+ (RTX 3000 series and newer) uses bf16 — the script detects this automatically.

### Option C — GPU Rental (vast.ai, RunPod)

Rent a GPU server by the hour — you SSH in like a normal Linux machine. A cheap RTX 3090 (~$0.20/hr) completes the run in minutes for cents.

1. Create an account at [vast.ai](https://vast.ai) or [runpod.io](https://runpod.io)
2. Rent an instance with a PyTorch template and ≥6 GB VRAM
3. Copy your files and run:

```bash
scp finetuning/synthetic_data_approved.jsonl user@<server-ip>:~/ -p <port>
ssh user@<server-ip> -p <port>

pip install unsloth trl transformers datasets mamba_ssm causal_conv1d
python finetuning/finetune.py --data synthetic_data_approved.jsonl
```

4. Copy the checkpoint back, then destroy the instance:

```bash
scp -r user@<server-ip>:~/output/ ./finetuning/output/
```

---

## Setup

Configure `finetuning/.env` with your teacher model API credentials (used for data generation and review — not needed for fine-tuning):

```env
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_API_KEY=gsk_...
LLM_MODEL=llama-3.3-70b-versatile
```

Works with Groq, OpenAI, OpenRouter, or a local Ollama instance. Groq has a generous free tier and is recommended for data generation.

---

## Step 1a — Generate Training Data from PDFs (optional)

If you have real syllabus PDFs, put them in `input_pdfs/` and run:

```bash
python finetuning/generate_training_data.py
python finetuning/generate_training_data.py --test-split 0.2  # also write a test set
```

Output: `finetuning/training_data.jsonl`

## Step 1b — Generate Synthetic Training Data (recommended)

No PDFs needed. A teacher model generates diverse synthetic schedule text and ground-truth labels simultaneously. A decision tree varies course type, format, date style, item density, and deliberate quirks/noise. API calls are parallelized.

```bash
python finetuning/generate_synthetic_data.py --n 200
python finetuning/generate_synthetic_data.py --n 200 --workers 8  # more parallelism
python finetuning/generate_synthetic_data.py --n 50 --append      # add to existing file
```

Output: `finetuning/synthetic_data.jsonl`

You can combine both sources:

```bash
cat finetuning/synthetic_data.jsonl finetuning/training_data.jsonl > finetuning/all_data.jsonl
```

## Step 2 — Review the Data

Review a small seed set manually, then let the AI review the rest using your decisions as examples. The reviewer cross-references each extracted item against the original schedule text to check factual accuracy.

```bash
python finetuning/review_data.py --file finetuning/synthetic_data.jsonl

# Review everything manually
python finetuning/review_data.py --manual

# Adjust how many you review before the AI takes over (default: 5)
python finetuning/review_data.py --seed 3
```

When flagging a seed example, give a specific reason — this is what the AI uses to calibrate the rest:

```
flag:  "Quiz 3 on 2/14 appears in the text but is missing from items"  ← useful
flag:  "has issues"                                                      ← not useful
```

Output: `finetuning/synthetic_data_approved.jsonl`

## Step 3 — Split into Train / Test

```bash
python finetuning/split_data.py --file finetuning/synthetic_data_approved.jsonl
```

Output: `finetuning/train_data.jsonl` and `finetuning/test_data.jsonl`

## Step 4 — Fine-tune (GPU required)

Run this on Colab, a rented GPU, or WSL with a local GPU. Install the Mamba kernels first or memory usage will be much higher than expected.

```bash
pip install mamba_ssm causal_conv1d   # required for efficient Mamba training

# Default: Granite 4.0 350M (Unsloth pre-quantized), auto train/eval split
python finetuning/finetune.py --data synthetic_data_approved.jsonl

# With pre-split eval set
python finetuning/finetune.py \
    --data finetuning/train_data.jsonl \
    --eval-data finetuning/test_data.jsonl

# Train on responses only (more efficient, correct tokens for Granite 4.0)
python finetuning/finetune.py \
    --data finetuning/train_data.jsonl \
    --train-on-responses-only

# Adjust hyperparameters
python finetuning/finetune.py --epochs 5 --lr 1e-4 --batch-size 1 --lora-r 32
```

Output: fine-tuned LoRA adapter in `finetuning/output/`

## Step 5 — Export to Ollama

Merges the LoRA adapter, converts to GGUF, and registers with Ollama. Auto-detects whether to use Docker (fast, no compilation) or Unsloth (fallback).

```bash
# Auto: uses Docker if available, Unsloth otherwise
python finetuning/export_to_ollama.py

# Force Unsloth backend (e.g. on Colab where Docker isn't available)
python finetuning/export_to_ollama.py --backend unsloth

# Custom name
python finetuning/export_to_ollama.py --name syllabus-extractor
```

**If running on Colab or a remote server** (no Ollama installed there): the script will print instructions and a Modelfile. Copy the `.gguf` file to your local machine and run:

```bash
# Update the FROM path in Modelfile to the local .gguf location, then:
ollama create syllabus-extractor -f finetuning/output/Modelfile
```

## Step 6 — Evaluate

Compare the fine-tuned model against the baseline on your local machine:

```bash
# Baseline (untuned)
python finetuning/evaluate.py --model granite4:350m

# Fine-tuned
python finetuning/evaluate.py --model syllabus-extractor

# Per-example detail
python finetuning/evaluate.py --model syllabus-extractor --verbose
```

Reports precision, recall, F1, and name similarity against your test set.

---

## Tips

- **Install mamba_ssm and causal_conv1d.** Without them, Granite 4.0 uses 5–8× more VRAM during training.
- **Synthetic + real data together beats either alone.** Synthetic data gives format diversity; real PDFs give realism.
- **Review reasons matter.** When flagging a seed example, name the specific item or date that's wrong.
- **Start small.** Generate 50 synthetic examples, review, fine-tune, evaluate. Scale up only if results are good.
- **Target metrics:** corpus recall ≥ 0.90, precision ≥ 0.90. See `ROADMAP.md` for what to do if you fall short.

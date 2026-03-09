# Fine-tuning a small model for syllabus extraction

Fine-tune a small model (Granite 1B, Gemma 1B, etc.) to match the quality of a large model (Llama 70B, GPT-4) while keeping inference fast and cheap.

## Prerequisites

- Python 3.10
- A large model for generating training data (Groq free tier works great)
- A GPU with ~8GB+ VRAM for training (or use Google Colab)
- Ollama installed locally for serving the final model

Install training dependencies (separate from the main project):

```bash
pip install unsloth datasets trl transformers
```

## Step 1: Collect syllabi

Put as many course syllabus PDFs as you can find into `input_pdfs/`. More variety = better generalization. Aim for 50+ if possible, but even 10-20 is a reasonable start.

## Step 2: Generate training data

Use a large teacher model to produce high-quality extractions from each PDF. The script reuses the same schedule detection and prompt format as `ollama_extract.py`.

```bash
# Groq (free, fast, recommended)
python finetuning/generate_training_data.py \
    --base-url https://api.groq.com/openai/v1 \
    --api-key gsk_YOUR_KEY \
    --model llama-3.3-70b-versatile

# Or OpenAI
python finetuning/generate_training_data.py \
    --base-url https://api.openai.com/v1 \
    --api-key sk-YOUR_KEY \
    --model gpt-4o

# Or a large local model
python finetuning/generate_training_data.py \
    --base-url http://localhost:11434/v1 \
    --model qwen3:32b
```

Output: `finetuning/training_data.jsonl` — one JSONL row per PDF with system/user/assistant messages.

## Step 3: Review the data

Spot-check the teacher model's output. Bad training data = bad fine-tuned model.

```bash
python finetuning/review_data.py
```

This walks through each example interactively. For each one you can:
- **a** — approve (looks correct)
- **f** — flag (has errors, needs manual correction)
- **s** — skip
- **q** — quit

Approved examples are saved to `finetuning/training_data_approved.jsonl`.

To manually fix flagged examples, edit `training_data.jsonl` directly — each line is a standalone JSON object with a `messages` array.

## Step 4: Fine-tune

Run QLoRA fine-tuning on a small base model. This takes ~10-30 minutes depending on dataset size and GPU.

```bash
# Granite 1B (IBM, good for structured extraction)
python finetuning/finetune.py --base-model unsloth/granite-3.1-1b-a400m-instruct

# Gemma 1B (Google)
python finetuning/finetune.py --base-model unsloth/gemma-3-1b-it

# Adjust training if needed
python finetuning/finetune.py \
    --base-model unsloth/granite-3.1-1b-a400m-instruct \
    --epochs 5 \
    --lr 1e-4 \
    --batch-size 1
```

Output: fine-tuned adapter saved to `finetuning/output/`.

## Step 5: Export to Ollama

Convert the fine-tuned model to GGUF and register it with Ollama so it works with the existing extraction scripts.

```bash
python finetuning/export_to_ollama.py --name syllabus-extractor
```

## Step 6: Use it

```bash
python ollama_extract.py --model syllabus-extractor
```

Use `--debug` to visually verify schedule detection is working correctly:

```bash
python ollama_extract.py --model syllabus-extractor --debug
```

## Tips

- **More data helps.** Even duplicating the same PDFs with slightly different teacher models (run step 2 twice with different models) can add diversity.
- **Review carefully.** A few bad examples can teach the model wrong patterns. Step 3 matters.
- **Start small.** Try 10-20 PDFs first, evaluate, then scale up if it's working.
- **Compare.** Run the same PDFs through both the teacher model and your fine-tuned model to see where quality drops.

"""Fine-tune a small model using Unsloth (QLoRA).

Takes training data in chat JSONL format and fine-tunes a small model.
Defaults to Granite 4.0 350M using Unsloth's pre-quantized version.

Usage:
    # Default: Granite 4.0 350M (Unsloth pre-quantized)
    python scripts/finetune.py

    # Other models
    python scripts/finetune.py --base-model unsloth/granite-3.1-1b-a400m-instruct
    python scripts/finetune.py --base-model unsloth/Llama-3.2-1B-Instruct

    # With pre-split train/eval data
    python scripts/finetune.py --data scripts/train_data.jsonl --eval-data scripts/test_data.jsonl

Requirements (install separately, Linux/WSL only):
    pip install unsloth trl transformers datasets
"""

import argparse
import json
import os
import random

from schoolio.schedule_detection import EXTRACT_TOOL


def load_jsonl(path):
    """Load JSONL chat data into Hugging Face Dataset format."""
    from datasets import Dataset

    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                ex = json.loads(line)
                rows.append({"messages": ex["messages"]})
    return Dataset.from_list(rows)


def split_dataset(dataset, eval_ratio=0.1, seed=42):
    """Split a Dataset into train/eval."""
    indices = list(range(len(dataset)))
    random.seed(seed)
    random.shuffle(indices)
    n_eval = max(1, int(len(indices) * eval_ratio))
    eval_idx = indices[:n_eval]
    train_idx = indices[n_eval:]
    return dataset.select(train_idx), dataset.select(eval_idx)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune a small model with QLoRA.")
    parser.add_argument(
        "--base-model",
        default="unsloth/granite-4.0-350m-unsloth-bnb-4bit",
        help="HuggingFace model ID (default: unsloth/granite-4.0-350m-unsloth-bnb-4bit)"
    )
    parser.add_argument(
        "--data",
        default=os.path.join(os.path.dirname(__file__), "training_data_approved.jsonl"),
        help="Training data JSONL (default: training_data_approved.jsonl)"
    )
    parser.add_argument(
        "--eval-data", default=None,
        help="Held-out eval JSONL. If omitted, 10%% of --data is used for eval."
    )
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs (default: 3)")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate (default: 2e-4)")
    parser.add_argument("--batch-size", type=int, default=2, help="Per-device train batch size (default: 2)")
    parser.add_argument("--eval-batch-size", type=int, default=1, help="Per-device eval batch size (default: 1)")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps (default: 4)")
    parser.add_argument("--lora-r", type=int, default=32, help="LoRA rank (default: 32)")
    parser.add_argument(
        "--max-seq-len", type=int, default=2048,
        help="Max sequence length in tokens (default: 2048)"
    )
    parser.add_argument(
        "--load-in-4bit", action="store_true", default=False,
        help="Quantize to 4-bit at load time. Leave off when using unsloth/*-bnb-4bit models (already quantized)."
    )
    parser.add_argument(
        "--train-on-responses-only", action="store_true", default=False,
        help="Mask system/user tokens from loss — only train on assistant responses. "
             "Requires correct --response-part and --instruction-part for your model's chat template."
    )
    parser.add_argument("--instruction-part", default="<|start_of_role|>user<|end_of_role|>", help="Chat template instruction token")
    parser.add_argument("--response-part", default="<|start_of_role|>assistant<|end_of_role|>", help="Chat template response token")
    parser.add_argument(
        "--output-dir",
        default=os.path.join(os.path.dirname(__file__), "output"),
        help="Output directory for the fine-tuned model"
    )
    args = parser.parse_args()

    import torch
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import train_on_responses_only
    from trl import SFTTrainer
    from transformers import TrainingArguments

    # bf16 requires Ampere+ (RTX 3000+, A100). T4 and older only support fp16.
    major, _ = torch.cuda.get_device_capability()
    use_bf16 = major >= 8
    print(f"GPU: {torch.cuda.get_device_name()} — using {'bf16' if use_bf16 else 'fp16'}")

    print(f"Loading base model: {args.base_model}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=args.max_seq_len,
        load_in_4bit=args.load_in_4bit,
    )

    # Granite 4.0 specific target modules (includes shared_mlp layers).
    # Falls back to standard attention + MLP for other architectures.
    granite4_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        "shared_mlp.input_linear", "shared_mlp.output_linear",
    ]
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=granite4_modules,
        lora_alpha=args.lora_r,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    print(f"Loading training data from {args.data}")
    if not os.path.exists(args.data):
        raise FileNotFoundError(f"Training data not found: {args.data}\nPass the correct path with --data")

    full_dataset = load_jsonl(args.data)
    if len(full_dataset) == 0:
        raise ValueError(f"Training file is empty: {args.data}")

    if args.eval_data:
        train_dataset = full_dataset
        eval_dataset = load_jsonl(args.eval_data)
    else:
        train_dataset, eval_dataset = split_dataset(full_dataset, eval_ratio=0.1)

    if len(train_dataset) == 0:
        raise ValueError(
            f"Train split is empty ({len(full_dataset)} total examples, all went to eval). "
            "Add more data or pass --eval-data separately."
        )

    print(f"  Train: {len(train_dataset)} examples")
    print(f"  Eval:  {len(eval_dataset)} examples")

    os.makedirs(args.output_dir, exist_ok=True)

    # Unsloth requires a formatting_func that converts messages → a single string.
    # Unsloth probes with a single example (messages = flat list of dicts) before
    # switching to batched calls (messages = list of lists), so handle both.
    # tools=[EXTRACT_TOOL] injects the function schema into the prompt so the model
    # learns to call it rather than emit raw JSON.
    def formatting_func(examples):
        msgs = examples["messages"]
        if isinstance(msgs[0], dict):
            return [tokenizer.apply_chat_template(msgs, tools=[EXTRACT_TOOL], tokenize=False, add_generation_prompt=False)]
        return [
            tokenizer.apply_chat_template(m, tools=[EXTRACT_TOOL], tokenize=False, add_generation_prompt=False)
            for m in msgs
        ]

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        formatting_func=formatting_func,
        args=TrainingArguments(
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.eval_batch_size,
            gradient_accumulation_steps=args.grad_accum,
            eval_accumulation_steps=4,
            warmup_steps=5,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            bf16=use_bf16,
            fp16=not use_bf16,
            fp16_full_eval=not use_bf16,
            optim="adamw_8bit",         # 8-bit Adam — cuts optimizer state memory ~3x
            weight_decay=0.001,
            lr_scheduler_type="linear",
            logging_steps=1,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            output_dir=args.output_dir,
            seed=3407,
        ),
    )

    if args.train_on_responses_only:
        # Only compute loss on assistant responses, not on system/user prompts.
        # Only enable this once you've verified the correct chat template tokens for your model:
        #   tokenizer.apply_chat_template([{"role":"user","content":"hi"},{"role":"assistant","content":"hello"}], tokenize=False)
        trainer = train_on_responses_only(
            trainer,
            instruction_part=args.instruction_part,
            response_part=args.response_part,
        )
        print(f"Training on responses only (response_part='{args.response_part}')")

    print("Starting training...")
    trainer.train()

    print(f"Saving to {args.output_dir}")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("Done.")


if __name__ == "__main__":
    main()

"""Fine-tune a small model using Unsloth (QLoRA).

Takes approved training data in chat JSONL format and fine-tunes a small
model like granite-3.1-1b-a400m-instruct or gemma-3-1b-it.

Usage:
    python finetuning/finetune.py --base-model unsloth/granite-3.1-1b-a400m-instruct
    python finetuning/finetune.py --base-model unsloth/gemma-3-1b-it

Requirements (install separately):
    pip install unsloth
"""

import argparse
import json
import os


def load_dataset(path):
    """Load JSONL chat data into Hugging Face Dataset format."""
    from datasets import Dataset

    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                ex = json.loads(line)
                rows.append({"messages": ex["messages"]})
    return Dataset.from_list(rows)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune a small model with QLoRA.")
    parser.add_argument(
        "--base-model", required=True,
        help="HuggingFace model ID (e.g. unsloth/granite-3.1-1b-a400m-instruct)"
    )
    parser.add_argument(
        "--data",
        default=os.path.join(os.path.dirname(__file__), "training_data_approved.jsonl"),
        help="Approved training data JSONL"
    )
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size")
    parser.add_argument(
        "--output-dir",
        default=os.path.join(os.path.dirname(__file__), "output"),
        help="Output directory for the fine-tuned model"
    )
    args = parser.parse_args()

    from unsloth import FastLanguageModel
    from trl import SFTTrainer
    from transformers import TrainingArguments

    print(f"Loading base model: {args.base_model}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=4096,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                         "gate_proj", "up_proj", "down_proj"],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
    )

    print(f"Loading training data from {args.data}")
    dataset = load_dataset(args.data)
    print(f"  {len(dataset)} examples")

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=TrainingArguments(
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=4,
            warmup_steps=5,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            fp16=True,
            logging_steps=1,
            output_dir=args.output_dir,
            seed=42,
        ),
    )

    print("Starting training...")
    trainer.train()

    print(f"Saving to {args.output_dir}")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("Done.")


if __name__ == "__main__":
    main()

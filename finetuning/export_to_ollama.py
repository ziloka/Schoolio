"""Export a fine-tuned model to Ollama for local inference.

Converts the QLoRA adapter to GGUF format and creates an Ollama model
so you can use it with the existing extraction scripts.

Usage:
    python finetuning/export_to_ollama.py --model-dir finetuning/output --name syllabus-extractor

    # Then use it:
    python ollama_extract.py --model syllabus-extractor
"""

import argparse
import os
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description="Export fine-tuned model to Ollama.")
    parser.add_argument(
        "--model-dir",
        default=os.path.join(os.path.dirname(__file__), "output"),
        help="Directory with fine-tuned model"
    )
    parser.add_argument(
        "--name", default="syllabus-extractor",
        help="Ollama model name (default: syllabus-extractor)"
    )
    parser.add_argument(
        "--quantization", default="q4_k_m",
        help="GGUF quantization type (default: q4_k_m)"
    )
    args = parser.parse_args()

    # Step 1: Merge LoRA and export to GGUF using Unsloth
    print("Merging LoRA adapter and converting to GGUF...")
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_dir,
        max_seq_length=4096,
        load_in_4bit=True,
    )

    gguf_dir = os.path.join(args.model_dir, "gguf")
    model.save_pretrained_gguf(
        gguf_dir,
        tokenizer,
        quantization_method=args.quantization,
    )

    # Step 2: Find the GGUF file
    gguf_files = [f for f in os.listdir(gguf_dir) if f.endswith(".gguf")]
    if not gguf_files:
        print("Error: no GGUF file found after conversion")
        return
    gguf_path = os.path.join(gguf_dir, gguf_files[0])
    print(f"GGUF file: {gguf_path}")

    # Step 3: Create Ollama Modelfile
    modelfile_content = f"""FROM {gguf_path}

SYSTEM "You extract graded items from course schedule text. Return a JSON array of objects, each with exactly 3 fields: name, due_date (MM/DD format), and type (one of: assignment, quiz, exam, lab, project, homework). Include every graded item. Do not skip any."

PARAMETER temperature 0
PARAMETER top_p 0
"""
    modelfile_path = os.path.join(args.model_dir, "Modelfile")
    with open(modelfile_path, "w") as f:
        f.write(modelfile_content)

    # Step 4: Create Ollama model
    print(f"Creating Ollama model '{args.name}'...")
    subprocess.run(["ollama", "create", args.name, "-f", modelfile_path], check=True)
    print(f"\nDone! Use with: python ollama_extract.py --model {args.name}")


if __name__ == "__main__":
    main()

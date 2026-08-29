"""Export a fine-tuned model to Ollama for local inference.

Two conversion backends are supported:

  Docker (default when available):
    Uses the pre-compiled llama.cpp Docker image — no compilation needed.
    Fast and reproducible. Requires Docker Desktop running locally.

  Unsloth (fallback):
    Uses Unsloth's built-in GGUF export. Compiles llama.cpp from source on
    the first run (~5 min), then caches it. Use this on Colab or anywhere
    Docker is unavailable.

Usage:
    # Local machine — auto-detects Docker
    python scripts/export_to_ollama.py

    # Force Unsloth backend (e.g. on Colab)
    python scripts/export_to_ollama.py --backend unsloth

    # Custom model dir and Ollama name
    python scripts/export_to_ollama.py --model-dir scripts/output --name syllabus-extractor
"""

import argparse
import os
import shutil
import subprocess
import sys

LLAMACPP_DOCKER_IMAGE = "ghcr.io/ggerganov/llama.cpp:full"

SYSTEM_PROMPT = (
    "You extract graded items from course schedule text. "
    "Return a JSON array of objects, each with exactly 3 fields: "
    "name, due_date (MM/DD format), and type "
    "(a short lowercase descriptor, e.g. assignment, quiz, exam, essay, paper, discussion). "
    "Include every graded item. Do not skip any."
)


# ---------------------------------------------------------------------------
# Backend detection
# ---------------------------------------------------------------------------


def docker_available() -> bool:
    if not shutil.which("docker"):
        return False
    result = subprocess.run(["docker", "info"], capture_output=True)
    return result.returncode == 0


# ---------------------------------------------------------------------------
# Docker-based conversion (fast, no compilation)
# ---------------------------------------------------------------------------


def convert_with_docker(merged_dir: str, gguf_dir: str, quantization: str) -> str:
    """Merge HF model → GGUF using the llama.cpp Docker image.

    Returns the path to the final quantized GGUF file.
    """
    os.makedirs(gguf_dir, exist_ok=True)
    abs_merged = os.path.abspath(merged_dir)
    abs_gguf = os.path.abspath(gguf_dir)

    # llama.cpp quantize expects uppercase (Q4_K_M not q4_k_m)
    quant_upper = quantization.upper()

    f16_name = "model_f16.gguf"
    final_name = f"model_{quantization}.gguf"

    # Step 1: HF safetensors → f16 GGUF
    print(f"  Pulling {LLAMACPP_DOCKER_IMAGE} (cached after first pull)...")
    print("  Converting HF model → f16 GGUF...")
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{abs_merged}:/model",
            "-v",
            f"{abs_gguf}:/output",
            LLAMACPP_DOCKER_IMAGE,
            "python",
            "/app/convert_hf_to_gguf.py",
            "/model",
            "--outfile",
            f"/output/{f16_name}",
            "--outtype",
            "f16",
        ],
        check=True,
    )

    # Step 2: Quantize f16 GGUF → target quantization
    print(f"  Quantizing to {quant_upper}...")
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{abs_gguf}:/output",
            LLAMACPP_DOCKER_IMAGE,
            "llama-quantize",
            f"/output/{f16_name}",
            f"/output/{final_name}",
            quant_upper,
        ],
        check=True,
    )

    # Clean up intermediate f16 file
    f16_path = os.path.join(abs_gguf, f16_name)
    if os.path.exists(f16_path):
        os.remove(f16_path)

    return os.path.join(abs_gguf, final_name)


# ---------------------------------------------------------------------------
# Unsloth-based conversion (fallback, compiles llama.cpp on first run)
# ---------------------------------------------------------------------------


def convert_with_unsloth(model, tokenizer, gguf_dir: str, quantization: str) -> str:  # type: ignore[no-untyped-def]
    """Convert to GGUF using Unsloth's built-in method.

    Compiles llama.cpp from source on the first run (~5 min), then caches it.
    """
    print("  Converting to GGUF via Unsloth (may compile llama.cpp on first run)...")
    model.save_pretrained_gguf(gguf_dir, tokenizer, quantization_method=quantization)

    gguf_files = [f for f in os.listdir(gguf_dir) if f.endswith(".gguf")]
    if not gguf_files:
        raise RuntimeError("No GGUF file produced by Unsloth export.")
    return os.path.join(gguf_dir, gguf_files[0])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Export fine-tuned model to Ollama.")
    parser.add_argument(
        "--model-dir",
        default=os.path.join(os.path.dirname(__file__), "output"),
        help="Directory containing the fine-tuned LoRA adapter (default: scripts/output)",
    )
    parser.add_argument("--name", default="syllabus-extractor", help="Ollama model name (default: syllabus-extractor)")
    parser.add_argument("--quantization", default="q4_k_m", help="GGUF quantization type (default: q4_k_m)")
    parser.add_argument(
        "--backend",
        choices=["auto", "docker", "unsloth"],
        default="auto",
        help="Conversion backend (default: auto — uses Docker if available, else Unsloth)",
    )
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        default=False,
        help="Load adapter in 4-bit. Leave off for unsloth/*-bnb-4bit base models.",
    )
    args = parser.parse_args()

    # Resolve backend
    if args.backend == "auto":
        use_docker = docker_available()
        print(f"Backend: {'Docker' if use_docker else 'Unsloth (Docker not found)'}")
    else:
        use_docker = args.backend == "docker"
        if use_docker and not docker_available():
            print("Error: Docker requested but not available. Use --backend unsloth.")
            sys.exit(1)
        print(f"Backend: {args.backend}")

    from unsloth import FastLanguageModel

    print(f"Loading fine-tuned model from {args.model_dir}...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_dir,
        max_seq_length=2048,
        load_in_4bit=args.load_in_4bit,
    )

    gguf_dir = os.path.join(args.model_dir, "gguf")

    if use_docker:
        # Save merged HF model first (no llama.cpp needed), then Docker converts
        merged_dir = os.path.join(args.model_dir, "merged")
        print(f"Saving merged model to {merged_dir}...")
        model.save_pretrained_merged(merged_dir, tokenizer, save_method="merged_16bit")
        gguf_path = convert_with_docker(merged_dir, gguf_dir, args.quantization)
    else:
        os.makedirs(gguf_dir, exist_ok=True)
        gguf_path = convert_with_unsloth(model, tokenizer, gguf_dir, args.quantization)

    print(f"GGUF: {gguf_path}")

    # Write Modelfile
    modelfile_path = os.path.join(args.model_dir, "Modelfile")
    with open(modelfile_path, "w") as f:
        f.write(f"FROM {gguf_path}\n\n")
        f.write(f'SYSTEM "{SYSTEM_PROMPT}"\n\n')
        f.write("PARAMETER temperature 0\n")
        f.write("PARAMETER top_p 0\n")

    # Register with Ollama
    if shutil.which("ollama"):
        print(f"Registering '{args.name}' with Ollama...")
        subprocess.run(["ollama", "create", args.name, "-f", modelfile_path], check=True)
        print(f"\nDone! Run: python extract.py --model {args.name}")
    else:
        print("\nOllama not found on this machine.")
        print(f"Copy {gguf_path} to your local machine, then:")
        print(f"  ollama create {args.name} -f Modelfile")
        print(f"\nModelfile written to: {modelfile_path}")
        print("Update the FROM path to the local GGUF location before running ollama create.")


if __name__ == "__main__":
    main()

"""Train the TinyGrad local extractor model.

Loads tokenized training data from prepare_extraction_data.py,
trains a TinyExtractorModel using binary cross-entropy loss,
and saves the trained weights.

Usage:
    python scripts/train_local_extractor.py
    python scripts/train_local_extractor.py --data-dir data/training/ --epochs 20 --lr 0.001
    python scripts/train_local_extractor.py --dim 128 --layers 4
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
from tinygrad import Context, Tensor, TinyJit, dtypes, nn
from tinygrad.nn.optim import AdamW

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from schoolio.local_extractor import MODEL_FILENAME, TinyExtractorModel


def compute_accuracy(logits: Tensor, targets: Tensor) -> float:
    preds = (logits.numpy() > 0).astype(np.float32)
    targets_np = targets.numpy()
    correct = (preds == targets_np).sum()
    return float(correct) / float(targets_np.size)


def compute_precision_recall(logits: Tensor, targets: Tensor) -> tuple[float, float, float]:
    preds = (logits.numpy() > 0).astype(np.float32)
    targets_np = targets.numpy()
    tp = (preds * targets_np).sum()
    fp = (preds * (1 - targets_np)).sum()
    fn = ((1 - preds) * targets_np).sum()
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TinyGrad local extractor")
    parser.add_argument("--data-dir", default="data/training/", help="Directory with tokens.npy, labels.npy")
    parser.add_argument("--output", default=None, help="Output path for model weights")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--dim", type=int, default=64, help="Model hidden dimension")
    parser.add_argument("--layers", type=int, default=2, help="Number of transformer layers")
    parser.add_argument("--heads", type=int, default=4, help="Number of attention heads")
    args = parser.parse_args()

    data_dir = args.data_dir
    tokens_path = os.path.join(data_dir, "tokens.npy")
    labels_path = os.path.join(data_dir, "labels.npy")

    if not os.path.exists(tokens_path):
        print(f"Training data not found at {data_dir}")
        sys.exit(1)

    tokens = np.load(tokens_path)
    labels = np.load(labels_path)

    n_total = len(tokens)
    n_val = max(1, int(n_total * 0.1))
    n_train = n_total - n_val
    seq_len = tokens.shape[1]

    train_tokens_np = tokens[:n_train]
    train_labels_np = labels[:n_train]
    val_tokens = Tensor(tokens[n_train:], dtype=dtypes.int32)
    val_labels = Tensor(labels[n_train:], dtype=dtypes.float32)

    batch_size = args.batch_size
    n_batches = n_train // batch_size
    n_used = n_batches * batch_size
    train_tokens_np = train_tokens_np[:n_used]
    train_labels_np = train_labels_np[:n_used]

    print(f"Training: {n_used} ({n_batches} batches of {batch_size}) | Val: {n_val} | Seq: {seq_len}")
    print(f"Positive ratio: {labels.mean():.4f} | Model: {args.dim}d/{args.layers}l/{args.heads}h")

    model = TinyExtractorModel(
        vocab_size=50257, dim=args.dim, num_layers=args.layers, num_heads=args.heads, max_seq_len=seq_len
    )
    params = model.get_parameters()
    n_params = sum(p.numel() for p in params)
    print(f"Params: {n_params:,}")
    optim = AdamW(params, lr=args.lr)

    @TinyJit
    def train_step(x: Tensor, y: Tensor) -> Tensor:
        logits = model(x).reshape(batch_size, seq_len)
        loss = logits.binary_crossentropy_logits(y)
        loss.backward()
        optim.step()
        optim.zero_grad()
        return loss.realize()

    print(f"Training {args.epochs} epochs...")
    t_start = time.perf_counter()

    with Context(TRAINING=1):
        for epoch in range(args.epochs):
            perm = np.random.permutation(n_used)
            train_tokens_shuffled = train_tokens_np[perm]
            train_labels_shuffled = train_labels_np[perm]
            epoch_loss = 0.0

            for batch_idx in range(n_batches):
                start = batch_idx * batch_size
                end = start + batch_size
                bx = Tensor(train_tokens_shuffled[start:end], dtype=dtypes.int32)
                by = Tensor(train_labels_shuffled[start:end], dtype=dtypes.float32)
                loss = train_step(bx, by)
                epoch_loss += float(loss.numpy())

            avg_loss = epoch_loss / n_batches
            val_logits = model(val_tokens)
            val_loss = float(val_logits.reshape(n_val, seq_len).binary_crossentropy_logits(val_labels).numpy())
            val_prec, val_rec, val_f1 = compute_precision_recall(val_logits, val_labels)
            val_acc = compute_accuracy(val_logits, val_labels)
            elapsed = time.perf_counter() - t_start

            print(
                f"Epoch {epoch + 1:2d}/{args.epochs} | "
                f"loss: {avg_loss:.4f} | val_loss: {val_loss:.4f} | "
                f"val_acc: {val_acc:.4f} | prec: {val_prec:.4f} | "
                f"rec: {val_rec:.4f} | f1: {val_f1:.4f} | {elapsed:.1f}s"
            )

    if args.output:
        output_path = args.output
    else:
        schoolio_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "schoolio")
        output_path = os.path.join(schoolio_dir, MODEL_FILENAME)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    state_np = {k: v.numpy() for k, v in nn.state.get_state_dict(model).items()}
    np.savez_compressed(output_path, **state_np)  # type: ignore[arg-type]
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()

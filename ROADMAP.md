# Roadmap

## Current State

The project can extract structured assignment data from course syllabus PDFs using a text-based LLM pipeline. A fine-tuning pipeline exists to train a smaller local model on teacher-generated examples.

---

## Phase 1 — Fine-tuning Baseline (in progress)

Goal: fine-tune Granite 4.0 Nano to match or exceed the teacher model on extraction quality, running fully locally.

- [x] Schedule detection (`schedule_detection.py`)
- [x] Text extraction pipeline (`extract.py`)
- [x] Training data generation from PDFs (`finetuning/generate_training_data.py`)
- [x] Synthetic data generation via decision tree, parallelized (`finetuning/generate_synthetic_data.py`)
- [x] Manual data review tool (`finetuning/review_data.py`)
- [x] Train/test split utility (`finetuning/split_data.py`)
- [x] QLoRA fine-tuning via Unsloth (`finetuning/finetune.py`) — default: Granite 4.0 Nano
- [x] Evaluation script with precision/recall/F1/name-similarity (`finetuning/evaluate.py`)
- [x] Export fine-tuned model to GGUF for Ollama (`finetuning/export_to_ollama.py`)
- [ ] Collect and label enough PDFs to train on (target: 50–100 syllabi)
- [ ] Run baseline evaluation on `granite4:350m` before fine-tuning
- [ ] Run fine-tuned model evaluation and compare to baseline

**Target metrics:** corpus recall ≥ 0.90, corpus precision ≥ 0.90, name similarity ≥ 0.85

---

## Phase 2 — DPO (if SFT plateaus)

If SFT F1 stalls below ~0.85, add preference-based training using extraction pairs.

- [ ] Generate rejected/chosen pairs from evaluate.py misses and hallucinations
- [ ] DPO training loop (TRL `DPOTrainer`)
- [ ] Re-evaluate and compare to Phase 1 checkpoint

**When to do this:** SFT recall < 0.80 or precision < 0.80 after hyperparameter tuning.

---

## Phase 3 — GRPO / RL (if DPO still insufficient)

If the model is still missing items or hallucinating after DPO, switch to reinforcement learning with a verifiable reward signal.

- [ ] Define reward function: weighted combination of recall, precision, and name similarity (all computable from `evaluate_example()`)
- [ ] GRPO training loop using TRL `GRPOTrainer`
- [ ] Reward shaping: penalize hallucinated items harder than missed items (missing data is safer than wrong data)
- [ ] Evaluate and compare to Phase 2 checkpoint

**When to do this:** DPO F1 still below 0.85, or model is confidently wrong on hallucinations.

---

## Phase 4 — Production Integration

- [ ] Integrate fine-tuned model back into `extract.py` as a drop-in replacement
- [ ] Add confidence/completeness heuristics (flag extractions with very few items relative to schedule length)
- [ ] Batch processing with parallel PDF workers
- [ ] Structured output validation — reject and retry if JSON is malformed

---

## Decision Tree

```
Run SFT (Phase 1)
    │
    ├── F1 ≥ 0.85 ──────────────────────────────► Phase 4 (ship it)
    │
    └── F1 < 0.85
            │
            ├── Precision low (hallucinations) ──► DPO (Phase 2)
            ├── Recall low (missing items) ───────► DPO or GRPO (Phase 2/3)
            └── Both low ─────────────────────────► GRPO from scratch (Phase 3)
```

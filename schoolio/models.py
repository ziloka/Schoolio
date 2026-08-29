from __future__ import annotations

from difflib import SequenceMatcher

from pydantic import BaseModel

from schoolio.schedule_detection import GradedItem


class MatchedItem(BaseModel):
    """A predicted item matched to its ground truth counterpart by (date, type) key."""

    predicted: GradedItem
    ground_truth: GradedItem


class MatchResult(BaseModel):
    matched: list[MatchedItem]
    extra: list[GradedItem]
    missed: list[GradedItem]


class EvalResult(BaseModel):
    n_gt: int
    n_pred: int
    n_matched: int
    precision: float
    recall: float
    f1: float
    avg_name_sim: float
    name_exact_rate: float
    missed_names: list[str]
    extra_names: list[str]
    latency: float = 0.0
    error: str | None = None


class InferenceResult(BaseModel):
    items: list[GradedItem]
    error: str | None = None


# ── Matching / evaluation logic (shared by evaluate.py and benchmark_extractors.py) ──


def _normalize_date(d: str) -> str:
    parts = d.strip().replace("-", "/").split("/")
    if len(parts) >= 2:
        try:
            return f"{int(parts[0])}/{int(parts[1])}"
        except ValueError:
            pass
    return d.strip().lower()


def _name_sim(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio()


def _item_key(item: GradedItem) -> tuple[str, str]:
    return (_normalize_date(item.due_date), item.type.lower().strip())


def match_items(predicted: list[GradedItem], ground_truth: list[GradedItem]) -> MatchResult:
    """Greedy match predicted items to ground truth by (date, type) key."""
    gt_remaining = list(ground_truth)
    matched: list[MatchedItem] = []
    extra: list[GradedItem] = []

    for pred in predicted:
        key = _item_key(pred)
        idx = next((i for i, g in enumerate(gt_remaining) if _item_key(g) == key), None)
        if idx is not None:
            matched.append(MatchedItem(predicted=pred, ground_truth=gt_remaining.pop(idx)))
        else:
            extra.append(pred)

    return MatchResult(matched=matched, extra=extra, missed=gt_remaining)


def evaluate_example(predicted: list[GradedItem], ground_truth: list[GradedItem]) -> EvalResult:
    match_result = match_items(predicted, ground_truth)

    n_pred = len(predicted)
    n_gt = len(ground_truth)
    n_matched = len(match_result.matched)

    precision = n_matched / n_pred if n_pred else 0.0
    recall = n_matched / n_gt if n_gt else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    name_sims = [_name_sim(m.predicted.name, m.ground_truth.name) for m in match_result.matched]
    avg_name_sim = sum(name_sims) / len(name_sims) if name_sims else 0.0
    name_exact = sum(1 for s in name_sims if s >= 0.95) / len(name_sims) if name_sims else 0.0

    return EvalResult(
        n_gt=n_gt,
        n_pred=n_pred,
        n_matched=n_matched,
        precision=precision,
        recall=recall,
        f1=f1,
        avg_name_sim=avg_name_sim,
        name_exact_rate=name_exact,
        missed_names=[m.name for m in match_result.missed],
        extra_names=[p.name for p in match_result.extra],
    )

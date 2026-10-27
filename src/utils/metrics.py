"""Evaluation metric: Recall@K."""
from typing import Iterable, Sequence


def recall_at_k(preds: Sequence[Sequence[str]], golds: Sequence[str], k: int = 10) -> float:
    """Fraction of instances whose gold id appears in the top-k predictions."""
    assert len(preds) == len(golds)
    hits = sum(1 for pred, gold in zip(preds, golds) if gold in pred[:k])
    return hits / len(golds)

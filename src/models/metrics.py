"""Pure-NumPy binary oracle metrics and validation threshold tuning."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def compute_auroc(labels: Sequence[int], probs: Sequence[float]) -> float:
    """Compute ROC-AUC via the Mann-Whitney / rank-sum identity (handles ties)."""
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(p, kind="mergesort")
    sorted_p = p[order]
    sorted_y = y[order]

    ranks = np.empty(len(p), dtype=np.float64)
    i = 0
    n = len(sorted_p)
    while i < n:
        j = i + 1
        while j < n and sorted_p[j] == sorted_p[i]:
            j += 1
        ranks[i:j] = 0.5 * ((i + 1) + j)
        i = j

    pos_rank_sum = float(np.sum(ranks[sorted_y == 1]))
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def compute_binary_metrics(
    labels: Sequence[int],
    probs: Sequence[float],
    *,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute binary oracle metrics at ``threshold`` plus threshold-free AUROC."""
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    preds = (p >= threshold).astype(np.int64)

    tp = int(np.sum((preds == 1) & (y == 1)))
    fp = int(np.sum((preds == 1) & (y == 0)))
    tn = int(np.sum((preds == 0) & (y == 0)))
    fn = int(np.sum((preds == 0) & (y == 1)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    accuracy = (tp + tn) / len(y) if len(y) > 0 else 0.0

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": float(fpr),
        "auroc": float(compute_auroc(y, p)),
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
    }


def tune_threshold(
    labels: Sequence[int],
    probs: Sequence[float],
    *,
    grid_size: int = 99,
) -> tuple[float, dict[str, float]]:
    """Select the probability threshold in ``(0, 1)`` maximizing validation F1."""
    best_thresh = 0.5
    best_metrics = compute_binary_metrics(labels, probs, threshold=0.5)

    for thresh in np.linspace(0.01, 0.99, grid_size):
        metrics = compute_binary_metrics(labels, probs, threshold=float(thresh))
        if metrics["f1"] > best_metrics["f1"]:
            best_thresh = float(thresh)
            best_metrics = metrics

    return best_thresh, best_metrics


__all__ = [
    "compute_auroc",
    "compute_binary_metrics",
    "tune_threshold",
]

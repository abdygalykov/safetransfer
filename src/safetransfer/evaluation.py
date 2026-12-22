"""Metrics for highly imbalanced fraud data."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def recall_at_fpr(y: np.ndarray, score: np.ndarray, fpr: float = 0.01) -> tuple[float, float]:
    """Recall when the threshold lets through at most `fpr` of honest transactions.
    Returns (recall, threshold)."""
    y = np.asarray(y)
    score = np.asarray(score)
    threshold = np.quantile(score[y == 0], 1 - fpr, method="higher")
    flagged = score > threshold
    return float(flagged[y == 1].mean()), float(threshold)


def precision_at_recall(y: np.ndarray, score: np.ndarray, recall: float = 0.9) -> float:
    precision, rec, _ = precision_recall_curve(y, score)
    ok = rec >= recall
    return float(precision[ok].max()) if ok.any() else 0.0


def summarize(y: np.ndarray, score: np.ndarray) -> dict:
    r1, _ = recall_at_fpr(y, score, 0.01)
    r01, _ = recall_at_fpr(y, score, 0.001)
    return {
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "recall_at_fpr_1pct": r1,
        "recall_at_fpr_0_1pct": r01,
        "precision_at_recall_90": precision_at_recall(y, score, 0.9),
    }

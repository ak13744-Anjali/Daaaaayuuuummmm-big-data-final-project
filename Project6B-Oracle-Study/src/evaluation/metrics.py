"""Evaluation metrics for the semantic-filter proxy.

Primary operating point: FIXED threshold 0.5 (DECISION_LOG D-010), labeled as a
baseline operating point. Headline threshold-independent metric: average
precision (PR-AUC). We compute positive-class precision/recall/F1, AP, and the
confusion matrix on the untouched test set.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


@dataclass
class ClassifierMetrics:
    precision: float
    recall: float
    f1: float
    average_precision: float
    threshold: float
    confusion: dict[str, int]
    support_positive: int
    support_negative: int
    note: str = "threshold=0.5 is a baseline operating point; AP is threshold-free"
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        d = {
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "average_precision": self.average_precision,
            "threshold": self.threshold,
            "confusion": self.confusion,
            "support_positive": self.support_positive,
            "support_negative": self.support_negative,
            "note": self.note,
        }
        d.update(self.extra)
        return d


def evaluate_predictions(
    y_true: np.ndarray,
    proba_positive: np.ndarray,
    *,
    threshold: float = 0.5,
) -> ClassifierMetrics:
    """Compute positive-class P/R/F1 at `threshold` + threshold-free AP."""
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba_positive, dtype=float)
    if y_true.shape[0] != proba.shape[0]:
        raise ValueError("y_true and proba length mismatch")
    if y_true.shape[0] == 0:
        raise ValueError("cannot evaluate on empty predictions")

    y_pred = (proba >= threshold).astype(int)

    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[1], average=None, zero_division=0
    )
    # Average precision needs both classes present in y_true to be meaningful.
    if len(np.unique(y_true)) < 2:
        ap = float("nan")
    else:
        ap = float(average_precision_score(y_true, proba))

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    return ClassifierMetrics(
        precision=float(p[0]),
        recall=float(r[0]),
        f1=float(f1[0]),
        average_precision=ap,
        threshold=threshold,
        confusion={"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        support_positive=int((y_true == 1).sum()),
        support_negative=int((y_true == 0).sum()),
    )


def macro_f1(y_true, y_pred) -> float:
    """Macro-averaged F1 over both classes at the given hard predictions.

    Used for the Chung-style anchor (Chung et al. report macro F1). Note Chung's
    setup differs (embeddings, teacher, splits, prevalence) — this is NOT a
    reproduction.
    """
    from sklearn.metrics import f1_score
    return float(f1_score(np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int),
                          average="macro", zero_division=0))


def acquisition_efficiency(positives_found: int, n_acquired: int) -> dict[str, float]:
    """Sampling-effectiveness summary (label efficiency)."""
    return {
        "positives_found": int(positives_found),
        "n_acquired": int(n_acquired),
        "positives_per_label": (positives_found / n_acquired) if n_acquired else 0.0,
    }

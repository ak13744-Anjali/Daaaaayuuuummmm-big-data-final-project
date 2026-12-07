"""The proxy (identical in every arm): Chung's student, logistic regression on frozen embeddings,
class_weight="balanced", threshold 0.5. Only the sampler differs between arms."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


class ConstantModel:
    """Fallback when the labelled set has one class (e.g. zero positives found). This IS Chung's failure mode,
    so it is recorded, not hidden: it predicts the observed rate and scores F1 = 0 at threshold 0.5."""

    def __init__(self, p: float):
        self.p = float(p)
        self.coef_ = None
        self.intercept_ = None
        self.degenerate = True

    def predict_proba(self, X):
        return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])


def fit_student(X: np.ndarray, y: np.ndarray, C: float = 1.0):
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return ConstantModel(y.mean() if len(y) else 0.0)
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=2000, solver="lbfgs")
    m.fit(X, y)
    m.degenerate = False
    return m


def snapshot(model) -> dict:
    if getattr(model, "degenerate", False):
        return {"degenerate": True, "p": model.p}
    return {"degenerate": False, "coef": model.coef_.ravel().astype(np.float32), "intercept": float(model.intercept_[0])}


def predict_from_snapshot(snap: dict, X: np.ndarray) -> np.ndarray:
    if snap["degenerate"]:
        return np.full(len(X), snap["p"])
    z = X @ snap["coef"] + snap["intercept"]
    return 1.0 / (1.0 + np.exp(-z))

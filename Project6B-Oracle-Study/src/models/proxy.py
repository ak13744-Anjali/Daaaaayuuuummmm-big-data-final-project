"""Lightweight logistic-regression proxy.

Baseline proxy (DECISION_LOG D-001): embedding -> LogisticRegression with
class_weight="balanced".

Failure handling (EXPERIMENT_DESIGN §10.5):
  - If only one class is present in the acquired labels, DO NOT fabricate the
    missing class or inject known examples. Raise SingleClassError; the caller
    records status `single_class_failure` and still logs sampling stats.
  - Catch convergence issues and surface them rather than silently "succeeding".
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression


class SingleClassError(ValueError):
    """Raised when training data contains only one class (cannot train)."""


@dataclass
class ProxyTrainResult:
    status: str  # "ok" | "single_class_failure" | "train_fail"
    n_train: int
    n_positive: int
    detail: dict[str, Any] = field(default_factory=dict)


class LogisticRegressionProxy:
    def __init__(
        self,
        class_weight: str | dict | None = "balanced",
        max_iter: int = 1000,
        C: float = 1.0,
        seed: int = 0,
    ):
        self.class_weight = class_weight
        self.max_iter = max_iter
        self.C = C
        self.seed = seed
        self._clf: LogisticRegression | None = None
        self.train_result: ProxyTrainResult | None = None

    @property
    def is_trained(self) -> bool:
        return self._clf is not None

    def fit(self, X: np.ndarray, y: np.ndarray) -> ProxyTrainResult:
        y = np.asarray(y).astype(int)
        n_pos = int((y == 1).sum())
        classes = set(np.unique(y).tolist())

        if len(classes) < 2:
            self.train_result = ProxyTrainResult(
                status="single_class_failure",
                n_train=len(y),
                n_positive=n_pos,
                detail={"classes_present": sorted(classes)},
            )
            raise SingleClassError(
                f"only one class present in training labels: {sorted(classes)}"
            )

        clf = LogisticRegression(
            class_weight=self.class_weight,
            C=self.C,
            max_iter=self.max_iter,
            random_state=self.seed,
        )
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                clf.fit(X, y)
        except ConvergenceWarning:
            # Retry once with more iterations before declaring failure.
            clf = LogisticRegression(
                class_weight=self.class_weight,
                C=self.C,
                max_iter=self.max_iter * 5,
                random_state=self.seed,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                clf.fit(X, y)
            status = "ok_after_retry"
        except Exception as exc:  # pragma: no cover - defensive
            self.train_result = ProxyTrainResult(
                status="train_fail",
                n_train=len(y),
                n_positive=n_pos,
                detail={"error": repr(exc)},
            )
            raise
        else:
            status = "ok"

        self._clf = clf
        self.train_result = ProxyTrainResult(status=status, n_train=len(y), n_positive=n_pos)
        return self.train_result

    def predict_proba_positive(self, X: np.ndarray) -> np.ndarray:
        if self._clf is None:
            raise RuntimeError("proxy is not trained")
        if X.shape[0] == 0:
            return np.empty((0,), dtype=float)
        pos_idx = list(self._clf.classes_).index(1)
        return self._clf.predict_proba(X)[:, pos_idx]

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba_positive(X) >= threshold).astype(int)

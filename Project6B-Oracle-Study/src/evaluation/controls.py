"""Matched-composition controls (Part 7, redesigned).

For an acquired sample with k positives and m negatives, draw MANY analysis-only
control training sets with the same (k, m) at random from the pool, train the
identical proxy, evaluate on the same test set, and locate the sampler's AP
within that control distribution.

Reported per run:
  - sampler_ap
  - matched_control_aps (ALL draws, not just the mean)
  - matched mean/std
  - sampler_percentile within its matched-control distribution (defined tie rule)
  - selection_effect = sampler_ap - matched_mean
  - k positives, m negatives, positive_depletion_fraction = k / pool_positives

S1 diagnostics (optional, Part 7):
  - pos_fixed: sampler-selected positives + random negatives
  - neg_fixed: random positives + sampler-selected negatives

k=0 (failed) runs: no proxy, percentile = N/A; handled by the caller.

CRITICAL: controls read gold labels for RETROSPECTIVE analysis ONLY; they never
influence acquisition or tuning. This module takes plain accessors, not an
AcquisitionContext.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from ..models.proxy import LogisticRegressionProxy, SingleClassError
from .metrics import evaluate_predictions


def default_metric_fn(y_true, proba) -> float:
    """Ordinary average precision (Jigsaw default)."""
    return evaluate_predictions(y_true, proba).average_precision


def _train_eval_ap(train_ids, feature_of, label_of, X_test, y_test, seed, metric_fn):
    """Train the proxy on `train_ids` and score X_test with `metric_fn`.

    P0.2: `metric_fn(y_true, proba)` MUST be the SAME metric used for the actual
    sampler (ordinary AP for Jigsaw; prevalence-adjusted AP for Civil/20NG), so
    sampler AP and all control APs are on one scale.
    """
    X = np.vstack([feature_of(i) for i in train_ids])
    y = np.array([label_of(i) for i in train_ids], dtype=int)
    proxy = LogisticRegressionProxy(seed=seed)
    try:
        proxy.fit(X, y)
    except SingleClassError:
        return None
    proba = proxy.predict_proba_positive(X_test)
    return float(metric_fn(y_test, proba))


def percentile_rank(value: float, distribution: Sequence[float]) -> float:
    """Percentile of `value` within `distribution` using the mid-rank tie rule:
    (#below + 0.5*#equal) / n, in [0,1]. Returns nan if distribution empty."""
    d = np.asarray([x for x in distribution if x is not None and not np.isnan(x)], dtype=float)
    if d.size == 0:
        return float("nan")
    below = np.sum(d < value)
    equal = np.sum(d == value)
    return float((below + 0.5 * equal) / d.size)


@dataclass
class MatchedCompositionResult:
    sampler_ap: float | None
    k_positive: int
    m_negative: int
    n_draws_requested: int
    n_draws_done: int
    matched_control_aps: list[float]
    matched_mean: float | None
    matched_std: float | None
    sampler_percentile: float | None
    selection_effect: float | None
    positive_depletion_fraction: float
    mc_uncertainty_sem: float | None  # Monte-Carlo SEM of the control mean
    diagnostics: dict[str, Any] = field(default_factory=dict)
    note: str = (
        "retrospective control; gold labels used for ANALYSIS ONLY, never for "
        "acquisition/tuning. Descriptive decomposition, not causal."
    )

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def matched_composition_analysis(
    *,
    acquired_ids: list[str],
    pool_ids: list[str],
    feature_of: Callable[[str], np.ndarray],
    label_of: Callable[[str], int],
    X_test: np.ndarray,
    y_test: np.ndarray,
    sampler_ap: float | None,
    n_draws: int = 200,
    seed: int = 0,
    metric_fn: Callable | None = None,
    sampler_positive_ids: list[str] | None = None,
    sampler_negative_ids: list[str] | None = None,
    run_s1_diagnostics: bool = False,
) -> MatchedCompositionResult:
    """Matched-composition decomposition for one acquired sample (Part 7).

    `metric_fn(y_true, proba)` (P0.2): the SAME metric as the actual sampler
    (ordinary AP or prevalence-adjusted AP). `seed` should be a deterministic
    CRN seed (P0.3: SHA-256-derived from dataset/setting/budget/k/m, NOT
    method/acquisition-seed) so runs with identical (k,m) share control draws.
    """
    if metric_fn is None:
        metric_fn = default_metric_fn
    rng = np.random.default_rng(seed)
    k = sum(1 for i in acquired_ids if label_of(i) == 1)
    m = len(acquired_ids) - k

    pool_pos = [i for i in pool_ids if label_of(i) == 1]
    pool_neg = [i for i in pool_ids if label_of(i) == 0]
    depletion = (k / len(pool_pos)) if pool_pos else float("nan")

    matched_aps: list[float] = []
    feasible = (k <= len(pool_pos)) and (m <= len(pool_neg)) and (k + m) > 0
    if feasible:
        for d in range(n_draws):
            pos = list(rng.choice(pool_pos, size=k, replace=False)) if k else []
            neg = list(rng.choice(pool_neg, size=m, replace=False)) if m else []
            ap = _train_eval_ap(pos + neg, feature_of, label_of, X_test, y_test,
                                seed + 1000 + d, metric_fn)
            if ap is not None:
                matched_aps.append(ap)

    mean = float(np.mean(matched_aps)) if matched_aps else None
    std = float(np.std(matched_aps)) if matched_aps else None
    sem = (std / np.sqrt(len(matched_aps))) if (std is not None and matched_aps) else None
    pct = (percentile_rank(sampler_ap, matched_aps)
           if (sampler_ap is not None and matched_aps) else None)
    sel = (sampler_ap - mean) if (sampler_ap is not None and mean is not None) else None

    diagnostics: dict[str, Any] = {}
    if run_s1_diagnostics and feasible and sampler_positive_ids is not None and sampler_negative_ids is not None:
        # pos_fixed: keep sampler positives, random negatives (same m).
        pf = []
        for d in range(n_draws):
            neg = list(rng.choice(pool_neg, size=m, replace=False)) if m else []
            ap = _train_eval_ap(list(sampler_positive_ids) + neg, feature_of, label_of,
                                X_test, y_test, seed + 2000 + d, metric_fn)
            if ap is not None:
                pf.append(ap)
        # neg_fixed: random positives, keep sampler negatives (same k).
        nf = []
        for d in range(n_draws):
            pos = list(rng.choice(pool_pos, size=k, replace=False)) if k else []
            ap = _train_eval_ap(pos + list(sampler_negative_ids), feature_of, label_of,
                                X_test, y_test, seed + 3000 + d, metric_fn)
            if ap is not None:
                nf.append(ap)
        diagnostics = {
            "pos_fixed_mean": float(np.mean(pf)) if pf else None,
            "pos_fixed_std": float(np.std(pf)) if pf else None,
            "pos_fixed_sem": float(np.std(pf) / np.sqrt(len(pf))) if pf else None,
            "pos_fixed_n": len(pf),
            "pos_fixed_aps": pf,
            "neg_fixed_mean": float(np.mean(nf)) if nf else None,
            "neg_fixed_std": float(np.std(nf)) if nf else None,
            "neg_fixed_sem": float(np.std(nf) / np.sqrt(len(nf))) if nf else None,
            "neg_fixed_n": len(nf),
            "neg_fixed_aps": nf,
            "note": "descriptive; positive and negative selection INTERACT "
                    "(not additive, not causal)",
        }

    return MatchedCompositionResult(
        sampler_ap=sampler_ap,
        k_positive=k,
        m_negative=m,
        n_draws_requested=n_draws,
        n_draws_done=len(matched_aps),
        matched_control_aps=matched_aps,
        matched_mean=mean,
        matched_std=std,
        sampler_percentile=pct,
        selection_effect=sel,
        positive_depletion_fraction=depletion,
        mc_uncertainty_sem=sem,
        diagnostics=diagnostics,
    )

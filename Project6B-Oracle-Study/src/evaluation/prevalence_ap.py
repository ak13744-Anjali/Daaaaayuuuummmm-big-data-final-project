"""Prevalence-adjusted average precision (C2).

For controlled prevalence sweeps we want AP as it WOULD look at a chosen target
prevalence pi, holding the class-conditional score distributions fixed. Standard
AP mixes in the evaluation-set prevalence, so comparing sweeps at different
prevalences is confounded.

Adjustment. At a score threshold t let:
  TPR(t) = P(score >= t | positive)   (recall)
  FPR(t) = P(score >= t | negative)
Then precision at target prevalence pi is:
  precision_pi(t) = pi*TPR(t) / ( pi*TPR(t) + (1-pi)*FPR(t) )
We sweep thresholds, build (recall, precision_pi) points, and integrate
precision over recall increments (same step-sum convention as sklearn AP:
  AP = sum_n (R_n - R_{n-1}) * P_n ).

ASSUMPTION (must be stated): class-conditional score distributions p(score|y)
are STABLE under prevalence change — i.e. changing pi reweights classes but does
not change how the model scores each class. This holds for a fixed model under
label-shift-only; it fails if the model/data distribution shifts with pi.

Edge cases handled & tested: ties (equal scores), constant scores, extreme pi
(0 or 1), empty-positive / empty-negative test sets. Verified to AGREE with
sklearn.average_precision_score when pi == evaluation prevalence.
"""
from __future__ import annotations

import numpy as np


def prevalence_adjusted_ap(
    y_true: np.ndarray,
    scores: np.ndarray,
    target_prevalence: float | None = None,
) -> float:
    """Average precision standardized to `target_prevalence`.

    If target_prevalence is None, uses the evaluation-set prevalence (then the
    result equals ordinary AP up to the tie convention).
    """
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    if y_true.shape[0] != scores.shape[0]:
        raise ValueError("y_true and scores length mismatch")
    n = y_true.shape[0]
    if n == 0:
        return float("nan")

    n_pos = int((y_true == 1).sum())
    n_neg = n - n_pos
    if n_pos == 0:
        # No positives: AP undefined (no recall axis). Return nan explicitly.
        return float("nan")
    if n_neg == 0:
        # All positive: precision is 1 at every recall -> AP = 1.
        return 1.0

    pi = (n_pos / n) if target_prevalence is None else float(target_prevalence)
    if not (0.0 <= pi <= 1.0):
        raise ValueError("target_prevalence must be in [0,1]")
    if pi == 0.0:
        # Degenerate deployment with no positives: precision ill-defined; by
        # convention AP -> 0 (no attainable positive precision).
        return 0.0
    if pi == 1.0:
        return 1.0

    # Sort by descending score; handle ties by grouping equal scores so all
    # members of a tie share the same threshold step (correct TPR/FPR at ties).
    order = np.argsort(-scores, kind="mergesort")
    s = scores[order]
    y = y_true[order]

    # Cumulative TP/FP at each unique score threshold.
    # Find boundaries where score changes (end of each tie-group).
    distinct = np.ones(n, dtype=bool)
    distinct[1:] = s[1:] != s[:-1]
    group_end = np.where(np.append(distinct[1:], True))[0]  # last index of each group

    cum_tp = np.cumsum(y == 1)
    cum_fp = np.cumsum(y == 0)

    tpr = cum_tp[group_end] / n_pos
    fpr = cum_fp[group_end] / n_neg

    denom = pi * tpr + (1.0 - pi) * fpr
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(denom > 0, (pi * tpr) / denom, 1.0)

    # Prepend the (recall=0) origin so the first increment is counted.
    recall = np.concatenate([[0.0], tpr])
    precision = np.concatenate([[prec[0]], prec])

    # AP = sum (R_n - R_{n-1}) * P_n  (sklearn step convention).
    ap = float(np.sum(np.diff(recall) * precision[1:]))
    return ap


def f1_at_prevalence(
    y_true: np.ndarray,
    scores: np.ndarray,
    target_prevalence: float,
    threshold: float = 0.5,
) -> float:
    """Positive-class F1 standardized to deployment prevalence pi (F1_pi).

    Uses the SAME label-shift reasoning as prevalence_adjusted_ap: estimate
    TPR/FPR from the (possibly differently-prevalent) evaluation set at the
    fixed decision `threshold`, then compute precision/recall/F1 as they would
    be at deployment prevalence pi:
      recall    = TPR
      precision_pi = pi*TPR / (pi*TPR + (1-pi)*FPR)
      F1_pi     = 2*P*R / (P+R)
    ASSUMPTION (stated): class-conditional score distributions are stable under
    the prevalence change (label shift only). Returns nan if TPR is undefined
    (no positives) and 0.0 if precision+recall == 0.
    """
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    if y.shape[0] != s.shape[0] or y.shape[0] == 0:
        return float("nan")
    pos = y == 1
    neg = ~pos
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0:
        return float("nan")
    pred = s >= threshold
    tpr = float(pred[pos].mean())                       # recall
    fpr = float(pred[neg].mean()) if n_neg else 0.0
    pi = float(target_prevalence)
    denom = pi * tpr + (1.0 - pi) * fpr
    precision = (pi * tpr / denom) if denom > 0 else 0.0
    recall = tpr
    if precision + recall == 0:
        return 0.0
    return float(2 * precision * recall / (precision + recall))

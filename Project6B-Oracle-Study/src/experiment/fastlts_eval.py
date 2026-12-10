"""Regenerate per-row test scores from saved acquisition histories (no re-acquire)
and compute the FAST-LTS evaluation.

Deterministic given saved acquired IDs + cached embeddings: for each
(method, query, seed, budget) prefix, retrain the evaluation LR on the acquired
(embedding, gold label) rows and score the frozen test set. Then:
  - F1_pi (deployment-prevalence F1) for every method/checkpoint,
  - paired two-level bootstrap FAST-LTS-S2 and FAST-LTS-S3 on AP/AP_pi and F1_pi,
  - 20NG positive-kind coverage (raw, overlap-aware rarefaction, effective #kinds).

SIMULATED GOLD-LABEL ACQUISITION — NOT LLM labeling. No new acquisition.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..evaluation.metrics import evaluate_predictions
from ..evaluation.prevalence_ap import prevalence_adjusted_ap, f1_at_prevalence
from ..models.proxy import LogisticRegressionProxy, SingleClassError


def score_prefix(ids, labels, feats, proxy_cfg, threshold=0.5):
    """Train LR on the (ids,labels) prefix, return test scores (or None if
    single-class)."""
    idx = feats.pool_index
    y = np.asarray(labels, dtype=int)
    if len(set(y.tolist())) < 2:
        return None
    X = feats.X_pool[[idx[i] for i in ids]]
    proxy = LogisticRegressionProxy(
        class_weight=proxy_cfg.get("class_weight", "balanced"),
        C=proxy_cfg.get("C", 1.0), max_iter=proxy_cfg.get("max_iter", 1000), seed=0)
    try:
        proxy.fit(X, y)
    except SingleClassError:
        return None
    return proxy.predict_proba_positive(feats.X_test).astype(np.float32)


def all_method_scores(histories, feats, budgets, proxy_cfg):
    """Return nested dict: scores[method][query][seed][budget] = test score vec
    (or None). Keys use seed=None for deterministic methods (S2) / per-budget
    single-shot methods (S0/S1).
    """
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for method, runs in histories.items():
        for r in runs:
            q = r.get("query_id"); s = r.get("seed")
            ids_full = r["acquired_ids"]; labs_full = r["acquired_labels"]
            rbudget = r.get("budget")  # S0/S1 are single-shot per budget
            if rbudget is not None:  # S0/S1: one prefix == its budget
                sc = score_prefix(ids_full, labs_full, feats, proxy_cfg)
                out[method][q][s][rbudget] = sc
            else:  # feedback trajectory: evaluate every checkpoint prefix
                for b in budgets:
                    if b <= len(ids_full):
                        sc = score_prefix(ids_full[:b], labs_full[:b], feats, proxy_cfg)
                        out[method][q][s][b] = sc
    return out


def metric_table(scores, feats, budgets, *, target_prev, fallback_ap):
    """Per method/query/seed/budget: AP (ordinary or prevalence-adjusted) and
    F1_pi. Failures (score None) get the fallback for AP and 0.0-ish handled."""
    y = feats.y_test
    def ap_of(sc):
        if sc is None:
            return None
        return (prevalence_adjusted_ap(y, sc, target_prev) if target_prev is not None
                else evaluate_predictions(y, sc).average_precision)
    def f1_of(sc):
        if sc is None:
            return None
        if target_prev is not None:
            return f1_at_prevalence(y, sc, target_prev, threshold=0.5)
        return evaluate_predictions(y, sc, threshold=0.5).f1
    rows = []
    for method, byq in scores.items():
        for q, bys in byq.items():
            for s, byb in bys.items():
                for b, sc in byb.items():
                    rows.append({"method": method, "query_id": q, "seed": s,
                                 "budget": b, "status": "ok" if sc is not None else "single_class_failure",
                                 "ap": ap_of(sc), "f1_pi": f1_of(sc)})
    return rows


# ---------------- 20NG kind coverage / rarefaction / effective #kinds --------
def kind_coverage(acquired_ids, acquired_labels, subtype_of_id, all_kinds):
    """Raw coverage + per-kind counts among acquired POSITIVES."""
    counts = {k: 0 for k in all_kinds}
    for i, y in zip(acquired_ids, acquired_labels):
        if y == 1 and i in subtype_of_id:
            k = subtype_of_id[i]
            if k in counts:
                counts[k] += 1
    covered = sum(1 for k in counts if counts[k] > 0)
    return {"per_kind_counts": counts, "n_kinds_covered": covered,
            "coverage": covered / len(all_kinds) if all_kinds else 0.0}


def effective_number_of_kinds(per_kind_counts):
    """Hill number q=1 (exp of Shannon entropy) over acquired-positive kind
    counts: the 'effective number' of positive kinds discovered."""
    c = np.array([v for v in per_kind_counts.values() if v > 0], dtype=float)
    if c.sum() == 0:
        return 0.0
    p = c / c.sum()
    H = -np.sum(p * np.log(p))
    return float(np.exp(H))


# A Monte-Carlo `rarefaction_expected_kinds` used to live here. It rarefied to a
# shared minimum depth across methods (set by S0's tiny yield), which forced ties
# by construction, and it counted kind tokens rather than items, which is wrong
# for multi-label kinds. Use the exact, item-level expectation in
# `src.evaluation.diversity.expected_kinds_covered_pool`:
#     P(kind j missed) = C(N - n_j, m) / C(N, m),
# evaluated at each run's own positive yield m against the pool's positives.

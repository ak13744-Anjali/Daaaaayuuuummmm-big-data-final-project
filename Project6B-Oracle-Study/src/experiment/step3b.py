"""Step 3B driver pieces: run S2/S3 with features-only interface (A1) and
authoritative label reconciliation (A2), saving complete raw artifacts (A4).

Key invariants:
  - Samplers receive ONLY a SamplerFeatures (embeddings + ids), never
    FrozenFeatures (which holds y_pool/y_test).
  - The runner trains/evaluates from the GoldLabelStore's authoritative revealed
    record, NOT the sampler's self-reported AcquisitionResult. It reconciles the
    two and fails loudly on any disagreement.
  - Anytime trajectory: a sampler runs once to the max budget; we evaluate at
    checkpoints by taking PREFIXES of the authoritative acquisition order.

SIMULATED GOLD-LABEL ACQUISITION — NOT LLM labeling.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..evaluation.metrics import evaluate_predictions
from ..evaluation.prevalence_ap import prevalence_adjusted_ap
from ..models.proxy import LogisticRegressionProxy, SingleClassError
from ..sampling.base import AcquisitionResult
from ..sampling.features_view import SamplerFeatures
from .gold_store import GoldLabelStore
from .step3a import FrozenFeatures


class ReconciliationError(RuntimeError):
    pass


def reconcile(acq: AcquisitionResult, store: GoldLabelStore) -> None:
    """A2: verify the sampler's self-report matches the store's authoritative
    reveal log. Fail loudly on ANY disagreement."""
    s_ids = list(acq.acquired_ids)
    g_ids = store.revealed_ids()
    if s_ids != g_ids:
        raise ReconciliationError(
            f"acquisition order/IDs disagree: sampler {len(s_ids)} vs store {len(g_ids)}"
        )
    if len(set(s_ids)) != len(s_ids):
        raise ReconciliationError("sampler reported duplicate IDs")
    s_labels = np.asarray(acq.acquired_labels).tolist()
    g_labels = store.revealed_labels().tolist()
    if s_labels != g_labels:
        raise ReconciliationError("acquired labels disagree with gold store record")
    if store.n_revealed > store.budget:
        raise ReconciliationError(
            f"unbudgeted labels: {store.n_revealed} > budget {store.budget}"
        )


def _make_sampler_features(feats: FrozenFeatures) -> SamplerFeatures:
    """A1: build the label-free view from the runner's FrozenFeatures."""
    return SamplerFeatures(feats.pool_ids, feats.X_pool, meta=feats.embed_meta)


def run_simple_trajectory(
    bundle,
    feats: FrozenFeatures,
    sampler_factory,
    *,
    budget: int,
    proxy_cfg: dict,
    threshold: float = 0.5,
    target_prevalence: float | None = None,
    method: str,
    extra: dict | None = None,
) -> dict[str, Any]:
    """Run a single-shot sampler (S0 random or S1 query top-K) at one budget,
    with A1 features-only interface + A2 reconciliation. Returns a result dict
    with the same metric fields as the feedback runner's checkpoints.

    Note: S0/S1 are not anytime-nested here (each budget is a separate draw);
    for S0 the single-permutation prefix property still holds across budgets via
    the sampler's own seed, but we run per-budget for simplicity/clarity.
    """
    store = GoldLabelStore.from_bundle(bundle, budget=budget)
    sf = _make_sampler_features(feats)
    ctx = store.make_context(feats.pool_ids, sampler_features=sf)
    acq = sampler_factory().acquire(ctx)
    reconcile(acq, store)

    ids = store.revealed_ids()
    y = store.revealed_labels().astype(int)
    n_pos = int((y == 1).sum())
    res = {"method": method, "budget": budget, "positives_found": n_pos,
           "negatives_found": int(budget - n_pos), "n_acquired": len(ids),
           "acquired_ids": ids, "acquired_labels": y.tolist(),
           "oracle": "SIMULATED GOLD-LABEL ACQUISITION — NOT LLM LABELING",
           **(extra or {})}
    if len(set(y.tolist())) < 2:
        res.update({"status": "single_class_failure", "average_precision": None,
                    "prevalence_adjusted_ap": None, "f1": None, "precision": None,
                    "recall": None, "test_scores": None})
        return res
    X = feats.X_pool[[feats.pool_index[i] for i in ids]]
    proxy = LogisticRegressionProxy(
        class_weight=proxy_cfg.get("class_weight", "balanced"),
        C=proxy_cfg.get("C", 1.0), max_iter=proxy_cfg.get("max_iter", 1000), seed=0)
    try:
        proxy.fit(X, y)
        proba = proxy.predict_proba_positive(feats.X_test)
        m = evaluate_predictions(feats.y_test, proba, threshold=threshold)
        padj = (prevalence_adjusted_ap(feats.y_test, proba, target_prevalence)
                if target_prevalence is not None else None)
        res.update({"status": "ok", "average_precision": m.average_precision,
                    "prevalence_adjusted_ap": padj, "f1": m.f1,
                    "precision": m.precision, "recall": m.recall,
                    "test_scores": proba.astype(np.float32).tolist()})
    except SingleClassError:
        res.update({"status": "single_class_failure", "average_precision": None,
                    "prevalence_adjusted_ap": None, "f1": None, "precision": None,
                    "recall": None, "test_scores": None})
    return res


def run_feedback_trajectory(
    bundle,
    feats: FrozenFeatures,
    sampler_factory,
    *,
    max_budget: int,
    checkpoints: list[int],
    proxy_cfg: dict,
    threshold: float = 0.5,
    target_prevalence: float | None = None,
    method: str,
    extra: dict | None = None,
) -> dict[str, Any]:
    """Run ONE anytime trajectory to `max_budget`; evaluate at each checkpoint
    using PREFIXES of the authoritative acquisition order.

    `sampler_factory()` returns a fresh sampler (so the trajectory is a single
    uninterrupted run). Returns a result dict with raw artifacts (A4).
    """
    store = GoldLabelStore.from_bundle(bundle, budget=max_budget)
    sf = _make_sampler_features(feats)
    ctx = store.make_context(feats.pool_ids, sampler_features=sf)

    sampler = sampler_factory()
    acq = sampler.acquire(ctx)
    reconcile(acq, store)  # A2 — authoritative

    # Authoritative acquisition order + gold labels.
    order_ids = store.revealed_ids()
    order_labels = store.revealed_labels().astype(int)
    pool_index = feats.pool_index
    X_test, y_test = feats.X_test, feats.y_test

    checkpoint_results = []
    for cp in checkpoints:
        if cp > len(order_ids):
            checkpoint_results.append({"budget": cp, "status": "budget_not_reached",
                                       "n_acquired": len(order_ids)})
            continue
        ids_cp = order_ids[:cp]
        y_cp = order_labels[:cp]
        n_pos = int((y_cp == 1).sum()); n_neg = int(cp - n_pos)
        res_cp = {"budget": cp, "positives_found": n_pos, "negatives_found": n_neg,
                  "acquired_ids": ids_cp, "acquired_labels": y_cp.tolist()}
        if len(set(y_cp.tolist())) < 2:
            res_cp.update({"status": "single_class_failure",
                           "average_precision": None, "prevalence_adjusted_ap": None,
                           "f1": None, "precision": None, "recall": None,
                           "test_scores": None})
        else:
            X_cp = feats.X_pool[[pool_index[i] for i in ids_cp]]
            proxy = LogisticRegressionProxy(
                class_weight=proxy_cfg.get("class_weight", "balanced"),
                C=proxy_cfg.get("C", 1.0), max_iter=proxy_cfg.get("max_iter", 1000), seed=0)
            try:
                proxy.fit(X_cp, y_cp)
                proba = proxy.predict_proba_positive(X_test)
                m = evaluate_predictions(y_test, proba, threshold=threshold)
                padj = (prevalence_adjusted_ap(y_test, proba, target_prevalence)
                        if target_prevalence is not None else None)
                res_cp.update({
                    "status": "ok",
                    "average_precision": m.average_precision,
                    "prevalence_adjusted_ap": padj,
                    "f1": m.f1, "precision": m.precision, "recall": m.recall,
                    "test_scores": proba.astype(np.float32).tolist(),  # raw artifact (A4)
                })
            except SingleClassError:
                res_cp.update({"status": "single_class_failure",
                               "average_precision": None, "prevalence_adjusted_ap": None,
                               "f1": None, "precision": None, "recall": None,
                               "test_scores": None})
        checkpoint_results.append(res_cp)

    return {
        "method": method,
        "oracle": "SIMULATED GOLD-LABEL ACQUISITION — NOT LLM LABELING",
        "max_budget": max_budget,
        "full_acquired_ids": order_ids,          # A4 raw
        "full_acquired_labels": order_labels.tolist(),
        "reconciled": True,
        "store_stats": store.stats(),
        "checkpoints": checkpoint_results,
        **(extra or {}),
    }

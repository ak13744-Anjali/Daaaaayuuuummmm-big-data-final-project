"""Step 3A experiment driver: BGE S0 vs S1 + references + matched controls.

Orchestrates (all with frozen BGE embeddings, identical test set / proxy):
  - embed full deduplicated dataset once (cached, validated),
  - S0 random baseline (20 seeds x budgets), failure accounting + Wilson CIs,
  - S1 query top-K (3 frozen paraphrases x budgets), deterministic,
  - zero-shot query AP (no labels) and fully-supervised reference ceiling,
  - matched-composition controls per eligible run (benchmark then target draws).

Everything is SIMULATED GOLD-LABEL ACQUISITION — NOT LLM labeling.
No S2/S3/S4. No paid calls.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..data.schema import DatasetBundle
from ..embeddings.embedder import BGEEmbedder
from ..evaluation.aggregate import aggregate_runs
from ..evaluation.controls import matched_composition_analysis
from ..evaluation.metrics import evaluate_predictions
from ..models.proxy import LogisticRegressionProxy, SingleClassError
from ..sampling.context import AcquisitionContext
from ..sampling.query_sampler import QueryTopKSampler, cosine_rank
from ..sampling.random_sampler import RandomSampler
from .gold_store import GoldLabelStore


@dataclass
class FrozenFeatures:
    """ID-aligned BGE features for pool + test, plus labels."""
    pool_ids: list[str]
    pool_index: dict
    X_pool: np.ndarray
    y_pool: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    embed_meta: dict


def embed_bundle(
    bundle: DatasetBundle, embedder: BGEEmbedder, cache_dir: str | Path
) -> tuple[FrozenFeatures, dict]:
    """Embed pool + test ONCE (cached, validated). Returns (features, timing)."""
    pool_ids = bundle.train[bundle.id_col].astype(str).tolist()
    pool_tx = bundle.train[bundle.text_col].astype(str).tolist()
    test_ids = bundle.test[bundle.id_col].astype(str).tolist()
    test_tx = bundle.test[bundle.text_col].astype(str).tolist()

    t0 = time.perf_counter()
    de_pool = embedder.embed_dataset(pool_ids, pool_tx, cache_dir=cache_dir,
                                     dataset_key=f"{bundle.name}_{bundle.meta.get('target')}_pool_{bundle.meta['split_fingerprint']}")
    t_pool = time.perf_counter() - t0
    t0 = time.perf_counter()
    de_test = embedder.embed_dataset(test_ids, test_tx, cache_dir=cache_dir,
                                     dataset_key=f"{bundle.name}_{bundle.meta.get('target')}_test_{bundle.meta['split_fingerprint']}")
    t_test = time.perf_counter() - t0

    feats = FrozenFeatures(
        pool_ids=pool_ids,
        pool_index={i: k for k, i in enumerate(pool_ids)},
        X_pool=de_pool.matrix,
        y_pool=bundle.train[bundle.label_col].to_numpy().astype(int),
        X_test=de_test.matrix,
        y_test=bundle.test[bundle.label_col].to_numpy().astype(int),
        embed_meta=embedder.metadata(),
    )
    timing = {"embed_pool_s": t_pool, "embed_test_s": t_test,
              "pool_rows": len(pool_ids), "test_rows": len(test_ids)}
    return feats, timing


def _train_eval(X_train, y_train, feats: FrozenFeatures, proxy_cfg, threshold):
    proxy = LogisticRegressionProxy(
        class_weight=proxy_cfg.get("class_weight", "balanced"),
        C=proxy_cfg.get("C", 1.0),
        max_iter=proxy_cfg.get("max_iter", 1000),
        seed=0,
    )
    try:
        proxy.fit(X_train, y_train)
    except SingleClassError:
        return None, "single_class_failure"
    proba = proxy.predict_proba_positive(feats.X_test)
    m = evaluate_predictions(feats.y_test, proba, threshold=threshold)
    return m, "ok"


def run_s0(bundle, feats, *, budget, seed, proxy_cfg, threshold):
    store = GoldLabelStore.from_bundle(bundle, budget=budget)
    ctx = store.make_context(feats.pool_ids)
    acq = RandomSampler(seed=seed).acquire(ctx)
    return _run_from_acq(bundle, feats, acq, proxy_cfg, threshold,
                         method="S0_random", extra={"seed": seed, "budget": budget})


def run_s1(bundle, feats, *, budget, query_id, query_vec, proxy_cfg, threshold):
    store = GoldLabelStore.from_bundle(bundle, budget=budget)
    ctx = store.make_context(feats.pool_ids)
    acq = QueryTopKSampler(query_id, query_vec, feats.X_pool, feats.pool_ids).acquire(ctx)
    return _run_from_acq(bundle, feats, acq, proxy_cfg, threshold,
                         method="S1_query_topk", extra={"query_id": query_id, "budget": budget})


def _run_from_acq(bundle, feats, acq, proxy_cfg, threshold, *, method, extra):
    ids = acq.acquired_ids
    X_train = np.vstack([feats.X_pool[feats.pool_index[i]] for i in ids])
    y_train = acq.acquired_labels
    m, status = _train_eval(X_train, y_train, feats, proxy_cfg, threshold)
    return {
        "method": method,
        "oracle": "SIMULATED GOLD-LABEL ACQUISITION — NOT LLM LABELING",
        "acquired_ids": ids,
        "positives_found": acq.positives_found,
        "negatives_found": acq.negatives_found,
        "n_acquired": acq.n_acquired,
        "status": status,
        "average_precision": None if m is None else m.average_precision,
        "f1": None if m is None else m.f1,
        "precision": None if m is None else m.precision,
        "recall": None if m is None else m.recall,
        **extra,
    }


def zero_shot_query_ap(query_vec, feats: FrozenFeatures) -> float:
    """AP of ranking the TEST set by similarity to the query (no labels)."""
    _, sims = cosine_rank(query_vec, feats.X_test,
                          [str(i) for i in range(len(feats.y_test))])
    # cosine_rank returns ids sorted; we need raw sims aligned to y_test order:
    q = query_vec / (np.linalg.norm(query_vec) or 1.0)
    M = feats.X_test
    norms = np.linalg.norm(M, axis=1); norms[norms == 0] = 1.0
    sims = (M / norms[:, None]) @ q
    from sklearn.metrics import average_precision_score
    if len(np.unique(feats.y_test)) < 2:
        return float("nan")
    return float(average_precision_score(feats.y_test, sims))


def supervised_ceiling(feats: FrozenFeatures, proxy_cfg, threshold) -> float | None:
    m, status = _train_eval(feats.X_pool, feats.y_pool, feats, proxy_cfg, threshold)
    return None if m is None else m.average_precision

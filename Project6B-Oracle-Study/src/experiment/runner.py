"""Random-baseline experiment runner (A1-refactored).

For each (budget, seed): the RUNNER owns the GoldLabelStore and builds a
restricted AcquisitionContext for the sampler. The sampler random-acquires via
the context; the runner trains the LR proxy on acquired (features, labels) and
evaluates on the untouched test set (AP primary, F1@0.5 secondary). Records
sampling stats, failure status, timings, and config.

Leakage rules enforced structurally:
  - the sampler receives ONLY an AcquisitionContext (no store, no label map);
  - features fit nothing on test (hashing is stateless; embeddings frozen);
  - threshold is fixed 0.5 (not tuned on test), AP is the primary metric.

Reconciliation: the runner cross-checks the sampler's claimed acquisitions
against the store's authoritative reveal log.

All oracle results are SIMULATED GOLD LABELS — NOT LLM labeling.
"""
from __future__ import annotations

import json
import platform
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from ..data.schema import DatasetBundle
from ..evaluation.metrics import acquisition_efficiency, evaluate_predictions
from ..models.features import HashingFeatures
from ..models.proxy import LogisticRegressionProxy, SingleClassError
from ..sampling.random_sampler import RandomSampler
from ..utils.timing import Timer
from .gold_store import GoldLabelStore, ORACLE_TAG


def _git_revision() -> str | None:
    try:
        import subprocess

        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except Exception:
        return None


def _environment() -> dict[str, Any]:
    env = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    try:
        import sklearn

        env["scikit_learn"] = sklearn.__version__
    except Exception:
        pass
    return env


def _build_features(
    texts_train, texts_test, feature_backend, seed, embedder, embedding_cache
):
    if feature_backend == "hashing":
        feats = HashingFeatures(seed=seed)
        return feats.transform(texts_train), feats.transform(texts_test)
    if feature_backend == "embedding":
        if embedder is None:
            raise ValueError("feature_backend='embedding' requires an embedder")
        return (
            embedder.embed(texts_train, cache=embedding_cache),
            embedder.embed(texts_test, cache=embedding_cache),
        )
    raise ValueError(f"unknown feature_backend {feature_backend!r}")


def run_random_baseline(
    bundle: DatasetBundle,
    *,
    budget: int,
    seed: int,
    feature_backend: str = "hashing",
    embedder=None,
    embedding_cache=None,
    threshold: float = 0.5,
    precomputed=None,
) -> dict[str, Any]:
    """Run one random-baseline cell. Returns a fully-serializable result dict.

    `precomputed`, if given, is a dict with keys:
      pool_feature_of: {id -> row index}, X_pool (n_pool, d), X_test, y_test
    so the driver can featurize ONCE and reuse across many runs (big speedup).
    """
    timer = Timer()
    dist = bundle.distribution()
    result: dict[str, Any] = {
        "oracle": ORACLE_TAG,
        "dataset": bundle.name,
        "predicate": bundle.predicate,
        "target": bundle.meta.get("target"),
        "method": "random",
        "budget": budget,
        "seed": seed,
        "feature_backend": feature_backend,
        "threshold": threshold,
        "primary_metric": "average_precision",
        "environment": _environment(),
        "git_revision": _git_revision(),
        "split_fingerprint": bundle.meta.get("split_fingerprint"),
        "dataset_distribution": dist,
        "acquisition_pool_prevalence": dist["train"]["prevalence"],
        "test_prevalence": dist["test"]["prevalence"],
    }

    # --- 1. Runner owns the store; sampler gets only a restricted context ---
    store = GoldLabelStore.from_bundle(bundle, budget=budget)
    pool_ids = bundle.train[bundle.id_col].astype(str).tolist()
    ctx = store.make_context(pool_ids=pool_ids)  # no features needed for random
    sampler = RandomSampler(seed=seed)
    with timer.stage("sampling_s"):
        acq = sampler.acquire(ctx)

    # Reconcile sampler claims vs store's authoritative reveal log.
    assert set(acq.acquired_ids) == set(store.revealed_ids()), "acq/store mismatch"
    assert store.n_revealed == acq.n_acquired, "reveal count mismatch"

    result["acquisition"] = acq.as_dict()
    result["acquisition"].update(
        acquisition_efficiency(acq.positives_found, acq.n_acquired)
    )
    result["store_stats"] = store.stats()

    # --- 2. Build features for acquired + test ---
    id_to_label = dict(zip(acq.acquired_ids, acq.acquired_labels.tolist()))
    y_train = np.array([id_to_label[i] for i in acq.acquired_ids], dtype=int)

    if precomputed is not None:
        # Reuse features computed once by the driver (aligned to pool/test ids).
        with timer.stage("featurize_s"):
            idx = precomputed["pool_index"]
            X_pool = precomputed["X_pool"]
            X_train = np.vstack([X_pool[idx[i]] for i in acq.acquired_ids])
            X_test = precomputed["X_test"]
            y_test = precomputed["y_test"]
    else:
        acquired_ids = set(acq.acquired_ids)
        train_mask = bundle.train[bundle.id_col].astype(str).isin(acquired_ids)
        acquired_df = bundle.train[train_mask]
        order = {i: k for k, i in enumerate(acq.acquired_ids)}
        acquired_df = acquired_df.assign(
            _o=acquired_df[bundle.id_col].astype(str).map(order)
        ).sort_values("_o")
        train_texts = acquired_df[bundle.text_col].astype(str).tolist()
        test_texts = bundle.test[bundle.text_col].astype(str).tolist()
        y_test = bundle.test[bundle.label_col].to_numpy().astype(int)
        with timer.stage("featurize_s"):
            X_train, X_test = _build_features(
                train_texts, test_texts, feature_backend, seed, embedder, embedding_cache
            )

    # --- 3. Train proxy (honest single-class failure handling) ---
    proxy = LogisticRegressionProxy(seed=seed)
    try:
        with timer.stage("train_s"):
            train_res = proxy.fit(X_train, y_train)
        result["proxy_train"] = asdict(train_res)
        result["status"] = train_res.status
    except SingleClassError as exc:
        result["proxy_train"] = asdict(proxy.train_result)
        result["status"] = "single_class_failure"
        result["failure_detail"] = str(exc)
        result["test_metrics"] = None  # no classifier -> no fabricated metrics
        result["timings"] = timer.as_dict()
        return result

    # --- 4. Evaluate on untouched test (AP primary) ---
    with timer.stage("inference_s"):
        proba = proxy.predict_proba_positive(X_test)
    metrics = evaluate_predictions(y_test, proba, threshold=threshold)
    result["test_metrics"] = metrics.as_dict()
    result["timings"] = timer.as_dict()
    return result


def save_result(result: dict[str, Any], out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = (
        f"{result['dataset']}_{result.get('target','NA')}_{result['method']}"
        f"_b{result['budget']}_s{result['seed']}_{result['feature_backend']}.json"
    )
    path = out_dir / name
    with path.open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, default=str)
    return path

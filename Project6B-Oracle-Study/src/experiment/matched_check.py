"""Matched-composition analysis wired to precomputed features (Part 7).

Retrospective controls only — gold labels used for analysis, never acquisition.
Works with any ID-aligned feature matrix (BGE embeddings for Step-3A official
runs; hashing for the pilot/tests).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ..data.schema import DatasetBundle
from ..evaluation.controls import matched_composition_analysis
from .gold_store import GoldLabelStore


def matched_composition_for_run(
    bundle: DatasetBundle,
    *,
    acquired_ids: list[str],
    sampler_ap: float | None,
    pool_index: dict,
    X_pool: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_draws: int = 200,
    seed: int = 0,
    sampler_positive_ids: list[str] | None = None,
    sampler_negative_ids: list[str] | None = None,
    run_s1_diagnostics: bool = False,
) -> dict[str, Any]:
    """Run the decomposition for one acquired sample using precomputed features."""
    store = GoldLabelStore.from_bundle(bundle, budget=len(bundle.train))
    label_map = store.pool_labels_for_analysis()  # analysis-only
    pool_ids = bundle.train[bundle.id_col].astype(str).tolist()

    res = matched_composition_analysis(
        acquired_ids=acquired_ids,
        pool_ids=pool_ids,
        feature_of=lambda i: X_pool[pool_index[i]],
        label_of=lambda i: label_map[i],
        X_test=X_test,
        y_test=y_test,
        sampler_ap=sampler_ap,
        n_draws=n_draws,
        seed=seed,
        sampler_positive_ids=sampler_positive_ids,
        sampler_negative_ids=sampler_negative_ids,
        run_s1_diagnostics=run_s1_diagnostics,
    )
    return res.as_dict()

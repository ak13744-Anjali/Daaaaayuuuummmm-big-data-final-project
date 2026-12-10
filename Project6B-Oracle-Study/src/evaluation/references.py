"""Reference controls and interfaces (Part E).

Implemented now (cheap, no adaptive sampling):
  - supervised_ceiling_ap: train the LR proxy on the ENTIRE acquisition pool
    (all gold labels) and evaluate on test — an upper-reference "ceiling".
  - positive_discovery_efficiency: positives found per label spent.

Interfaces/specs prepared for later steps (documented, not fully run here):
  - zero_shot_query_similarity_ranking (S1-adjacent, no labels)
  - hard_negative_composition
  - positive_subtype_coverage (20 Newsgroups)
  - table_level_retrieval_metrics (uses acquired labels)

GOLD-LABEL FIREWALL: these reference computations use gold labels for
ANALYSIS/REFERENCE only. They are import-isolated from `src.sampling` and must
never be invoked from sampler decision logic.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from ..models.proxy import LogisticRegressionProxy, SingleClassError
from .metrics import evaluate_predictions


def supervised_ceiling_ap(
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    seed: int = 0,
    threshold: float = 0.5,
) -> float | None:
    """AP of the LR proxy trained on ALL pool labels (reference ceiling)."""
    proxy = LogisticRegressionProxy(seed=seed)
    try:
        proxy.fit(X_pool, y_pool)
    except SingleClassError:
        return None
    proba = proxy.predict_proba_positive(X_test)
    return evaluate_predictions(y_test, proba, threshold=threshold).average_precision


def positive_discovery_efficiency(positives_found: int, n_acquired: int) -> dict:
    return {
        "positives_found": int(positives_found),
        "n_acquired": int(n_acquired),
        "positives_per_label": (positives_found / n_acquired) if n_acquired else 0.0,
    }


# ----- interfaces/specs for later steps (not full experiments) -----
def zero_shot_query_similarity_ranking_spec() -> dict:
    return {
        "status": "interface_planned",
        "idea": "rank pool/test by cosine(query_embedding, doc_embedding); no labels",
        "use": "label-free reference and the core of sampler S1",
        "metric": "AP of the ranking on test (treat similarity as score)",
    }


def hard_negative_composition_spec() -> dict:
    return {
        "status": "interface_planned",
        "idea": "fraction of acquired negatives that are high-similarity to the query",
        "use": "characterise negative difficulty of an acquired sample",
    }


def positive_subtype_coverage_spec() -> dict:
    return {
        "status": "interface_planned",
        "dataset": "20 Newsgroups (distinct topic subclasses as the positive)",
        "idea": "count distinct positive subtypes among acquired positives",
        "why": "defensible diversity metric (Jigsaw overlapping labels are NOT subtypes)",
    }


def table_level_retrieval_metrics_spec() -> dict:
    return {
        "status": "interface_planned",
        "idea": "rank the whole table by proxy score, incorporating labels ALREADY "
                "acquired (acquired positives are known hits), report P@k/R@k",
        "note": "acquired labels count; test labels never used for acquisition",
    }

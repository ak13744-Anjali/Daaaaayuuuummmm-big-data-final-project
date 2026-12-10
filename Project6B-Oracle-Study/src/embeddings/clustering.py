"""Cached k-means cluster assignments (predicate-independent).

The clustering depends only on the pool embeddings + k, not on the predicate,
so we compute it ONCE per (dataset split, k, embedder) and reuse it across
methods, prevalence levels, and seeds (FAST-LTS, ablations). Cached as .npz,
content-addressed by split fingerprint + embedder-metadata + k, aligned to the
ordered pool record ids. Loaded with allow_pickle=False.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans


def kmeans_labels(
    pool_ids,
    X_pool: np.ndarray,
    *,
    n_clusters: int,
    cache_dir: str | Path,
    dataset_key: str,
    embed_meta: dict,
    random_state: int = 0,
) -> np.ndarray:
    """Return ID-aligned cluster labels for `pool_ids`, cached.

    k-means is fit on pool embeddings ONLY (no labels). Cache validity requires
    the ordered pool ids, k, and embedder metadata to match.
    """
    pool_ids = [str(i) for i in pool_ids]
    k = min(n_clusters, X_pool.shape[0])
    meta = {"k": k, "embed": embed_meta, "random_state": random_state}
    meta_fp = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()[:16]
    cache_dir = Path(cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{dataset_key}__kmeans{k}__{meta_fp}.npz"

    ids_blob = "\n".join(pool_ids).encode("utf-8")
    if path.exists():
        try:
            with np.load(path, allow_pickle=False) as data:
                cached_ids = bytes(data["ids_blob"]).decode("utf-8").split("\n")
                labels = data["labels"]
            if cached_ids == pool_ids and labels.shape[0] == len(pool_ids):
                return labels
        except Exception:
            pass  # recompute on any mismatch/corruption

    km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    labels = km.fit_predict(X_pool).astype(np.int32)
    np.savez(path, labels=labels,
             ids_blob=np.frombuffer(ids_blob, dtype=np.uint8),
             meta_blob=np.frombuffer(json.dumps(meta, sort_keys=True).encode(), dtype=np.uint8))
    return labels

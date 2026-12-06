"""Step 4: cluster the pool once (LTS clusters once; BERTopic in the paper, spherical k-means here).

k-means on L2-normalised embeddings == spherical k-means up to centroid normalisation. No noise cluster
(HDBSCAN puts a large share of points in -1, which would be an un-pullable or giant arm).
Clusters smaller than one batch are merged into the nearest centroid so every arm can supply a full batch.
"""
from __future__ import annotations

import hashlib

import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans


def fit_clusters(X: np.ndarray, k: int, seed: int, min_size: int):
    if len(X) > 200_000:
        km = MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=8192, n_init=3, max_iter=200)
    else:
        km = KMeans(n_clusters=k, random_state=seed, n_init=3)
    labels = km.fit_predict(X).astype(np.int32)
    centers = km.cluster_centers_.astype(np.float32)
    labels = _merge_small(X, labels, centers, min_size)
    # relabel to 0..K'-1
    _, labels = np.unique(labels, return_inverse=True)
    return labels.astype(np.int32)


def _merge_small(X, labels, centers, min_size):
    labels = labels.copy()
    alive = np.ones(len(centers), bool)
    while True:
        sizes = np.bincount(labels, minlength=len(centers))
        small = [c for c in np.argsort(sizes) if alive[c] and 0 < sizes[c] < min_size]
        dead = [c for c in range(len(centers)) if alive[c] and sizes[c] == 0]
        for c in dead:
            alive[c] = False
        if not small or alive.sum() <= 1:
            return labels
        c = small[0]
        alive[c] = False
        idx = np.where(labels == c)[0]
        sims = X[idx] @ centers[alive].T
        labels[idx] = np.where(alive)[0][sims.argmax(1)]


def cluster_hash(labels: np.ndarray) -> str:
    return hashlib.sha256(labels.astype(np.int32).tobytes()).hexdigest()[:16]

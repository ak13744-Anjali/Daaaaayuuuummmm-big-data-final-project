"""Feature backends for the proxy.

Two options, selected per run:
  - "embedding": BGE-small embeddings (the research feature; needs the model).
  - "hashing":  sklearn HashingVectorizer (deterministic, offline, no download)
                used for fast smoke tests and as a fallback when the embedding
                model is unavailable. Clearly recorded in run metadata so results
                are never confused with embedding-based results.

The feature backend is fit ONLY on acquired/training text (leakage rule): the
hashing vectorizer is stateless (no vocabulary learned from test), and for
embeddings the model is pretrained and frozen (no fitting on any split).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer


class HashingFeatures:
    """Deterministic, stateless text features (no fitting, no leakage).

    Step 3A fix (Part 2): returns a SPARSE CSR matrix by default. Previously
    `.toarray()` densified to (n, 4096) float32 — ~1.7 GB for the 103K pool —
    wasteful and a scaling hazard. sklearn LogisticRegression accepts sparse
    input directly, so densification is unnecessary. `dense=True` is available
    for the few places that truly need a dense array (e.g. row-indexing helpers).
    """

    def __init__(self, n_features: int = 2**12, seed: int = 0, dense: bool = False):
        self.n_features = n_features
        self.dense = dense
        self._vec = HashingVectorizer(
            n_features=n_features,
            alternate_sign=False,
            norm="l2",
            ngram_range=(1, 2),
        )
        self.backend = "hashing"

    def transform(self, texts: Sequence[str]):
        X = self._vec.transform([str(t) for t in texts]).astype(np.float32)
        return X.toarray() if self.dense else X

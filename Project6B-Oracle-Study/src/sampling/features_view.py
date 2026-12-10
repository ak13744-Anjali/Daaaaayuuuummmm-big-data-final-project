"""SamplerFeatures — the ONLY feature object a sampler may receive.

Contains strictly what the protocol permits a sampler to see:
  - ordered pool record ids,
  - an ID-aligned embedding matrix (read-only view),
  - optional public metadata (e.g. embed config) — NEVER labels.

It exposes NO gold-label array, no hidden-label mapping, no labeled DataFrame,
and no analysis-only object. The embedding matrix is marked read-only so a
sampler cannot mutate shared frozen features.

A1 rationale: the runner's FrozenFeatures holds y_pool/y_test; that container
must never reach a sampler. Samplers get a SamplerFeatures built from the
embeddings only.
"""
from __future__ import annotations

import numpy as np


class SamplerFeatures:
    __slots__ = ("_pool_ids", "_index", "_X", "_meta")

    def __init__(self, pool_ids, X_pool: np.ndarray, meta: dict | None = None):
        self._pool_ids = [str(i) for i in pool_ids]
        if X_pool.shape[0] != len(self._pool_ids):
            raise ValueError("X_pool rows must align with pool_ids")
        self._index = {rid: k for k, rid in enumerate(self._pool_ids)}
        # read-only view: block accidental/edge mutation of shared frozen array
        self._X = X_pool.view()
        self._X.flags.writeable = False
        self._meta = dict(meta or {})

    @property
    def pool_ids(self) -> list[str]:
        return list(self._pool_ids)

    @property
    def embeddings(self) -> np.ndarray:
        """ID-aligned, read-only embedding matrix (rows match pool_ids)."""
        return self._X

    @property
    def meta(self) -> dict:
        return dict(self._meta)

    @property
    def n_pool(self) -> int:
        return len(self._pool_ids)

    @property
    def dim(self) -> int:
        return int(self._X.shape[1]) if self._X.ndim == 2 else 0

    def index_of(self, record_id: str) -> int:
        return self._index[str(record_id)]

    def vector(self, record_id: str) -> np.ndarray:
        return self._X[self._index[str(record_id)]]

    def subset(self, record_ids) -> np.ndarray:
        idx = [self._index[str(i)] for i in record_ids]
        return self._X[idx]

"""S1 — Query-similarity top-K sampler (deterministic).

Given a frozen query embedding and ID-aligned pool embeddings, rank pool records
by cosine similarity to the query and acquire labels in ranking order up to the
budget. Deterministic: ties broken by ascending record id (stable).

Leakage-safe: receives only an AcquisitionContext. The query embedding and pool
features are passed in by the runner (permitted features / query vector); the
sampler never sees labels except via ctx.request_label.

NOT a stochastic method: the three frozen paraphrases are distinct deterministic
query variants, reported separately (PROTOCOL §6), not random seeds.
"""
from __future__ import annotations

import numpy as np

from .base import AcquisitionResult, Sampler
from .context import AcquisitionContext


def cosine_rank(query_vec: np.ndarray, pool_matrix: np.ndarray, pool_ids: list[str]):
    """Return (ranked_ids, sims): pool ids sorted by descending cosine sim,
    ties broken by ascending id.

    Assumes vectors are L2-normalized (BGE normalize=True), so cosine = dot.
    If not normalized, we normalize defensively here.
    """
    q = query_vec.astype(np.float64)
    qn = np.linalg.norm(q)
    if qn > 0:
        q = q / qn
    M = pool_matrix.astype(np.float64)
    norms = np.linalg.norm(M, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    sims = (M / norms) @ q  # (n_pool,)

    # Deterministic order: primary = -sim, secondary = id ascending.
    order = sorted(range(len(pool_ids)), key=lambda k: (-sims[k], pool_ids[k]))
    return [pool_ids[k] for k in order], sims


class QueryTopKSampler(Sampler):
    name = "query_topk"

    def __init__(self, query_id: str, query_vec: np.ndarray, pool_matrix: np.ndarray, pool_ids: list[str]):
        self.query_id = query_id
        self.query_vec = query_vec
        self.pool_matrix = pool_matrix
        self.pool_ids = [str(i) for i in pool_ids]

    def acquire(self, ctx: AcquisitionContext, **_) -> AcquisitionResult:
        ranked, _sims = cosine_rank(self.query_vec, self.pool_matrix, self.pool_ids)
        k = ctx.remaining_budget
        for rid in ranked[:k]:
            ctx.request_label(rid)
        return self._finalize(
            ctx, method=self.name, extra={"query_id": self.query_id}
        )

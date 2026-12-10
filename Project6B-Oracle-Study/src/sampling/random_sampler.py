"""Uniform random sampler (S0 — Chung's default).

Selects `budget` distinct ids uniformly at random from the acquisition pool and
acquires their labels through the AcquisitionContext. Deterministic given `seed`.

Nestedness: using a single seeded permutation and taking the first B ids means
the budget-B acquisition is a PREFIX of the budget-B' acquisition for B < B'.
Random acquisitions are therefore nested across budgets, so one anytime
trajectory can be evaluated at every budget checkpoint.

It reads ONLY ctx.all_pool_ids() and calls ctx.request_label(id). It never
touches labels of unselected rows (leakage-safe by construction).
"""
from __future__ import annotations

import numpy as np

from .base import AcquisitionResult, Sampler
from .context import AcquisitionContext


class RandomSampler(Sampler):
    name = "random"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def acquire(self, ctx: AcquisitionContext, **_) -> AcquisitionResult:
        rng = np.random.default_rng(self.seed)
        pool = np.array(ctx.all_pool_ids(), dtype=object)
        if len(pool) == 0:
            raise ValueError("empty acquisition pool")

        k = min(ctx.remaining_budget, len(pool))
        order = rng.permutation(len(pool))  # single permutation -> nested prefixes
        chosen = pool[order[:k]]
        for rid in chosen:
            ctx.request_label(str(rid))

        return self._finalize(ctx, method=self.name, extra={"seed": self.seed})

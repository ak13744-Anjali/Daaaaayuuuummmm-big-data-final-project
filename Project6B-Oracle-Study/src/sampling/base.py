"""Sampling interface (A1-refactored).

A Sampler decides WHICH acquisition-pool ids to label, under a fixed budget,
using ONLY an AcquisitionContext:
  - ctx.unlabeled_ids() / ctx.all_pool_ids()  (ids, no labels),
  - ctx.features() / ctx.feature_for(id)       (permitted features),
  - ctx.acquired_items()                        (its own history),
  - ctx.remaining_budget,
  - ctx.request_label(id)                       (budget-enforcing).

Samplers never receive a GoldOracle/GoldLabelStore, a labeled DataFrame, or the
hidden-label mapping. All acquired labels count toward the same budget B.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .context import AcquisitionContext


@dataclass
class AcquisitionResult:
    acquired_ids: list[str]
    acquired_labels: np.ndarray
    order: list[str]
    positives_found: int
    negatives_found: int
    n_acquired: int
    budget: int
    method: str
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        d = {
            "method": self.method,
            "budget": self.budget,
            "n_acquired": self.n_acquired,
            "positives_found": self.positives_found,
            "negatives_found": self.negatives_found,
            "positives_per_label": (
                self.positives_found / self.n_acquired if self.n_acquired else 0.0
            ),
        }
        d.update(self.extra)
        return d


class Sampler:
    """Abstract base. Subclasses implement `acquire(ctx)`."""

    name: str = "base"

    def acquire(self, ctx: AcquisitionContext, **kwargs) -> AcquisitionResult:
        raise NotImplementedError

    @staticmethod
    def _finalize(ctx: AcquisitionContext, method: str, extra: dict | None = None) -> AcquisitionResult:
        labels = ctx.acquired_labels()
        n_pos = int((labels == 1).sum()) if labels.size else 0
        return AcquisitionResult(
            acquired_ids=ctx.acquired_ids(),
            acquired_labels=labels,
            order=ctx.acquired_ids(),
            positives_found=n_pos,
            negatives_found=int(ctx.n_acquired - n_pos),
            n_acquired=ctx.n_acquired,
            budget=ctx.budget,
            method=method,
            extra=extra or {},
        )

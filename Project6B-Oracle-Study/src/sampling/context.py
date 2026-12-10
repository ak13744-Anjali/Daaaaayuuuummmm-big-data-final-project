"""AcquisitionContext — the ONLY interface a sampler is given.

Samplers used to receive the whole GoldOracle, whose `_id_to_label` attribute
exposed every hidden label without spending budget. Ownership is now separated:

  - The experiment runner owns the complete gold-label store (GoldLabelStore).
  - A sampler receives an AcquisitionContext exposing ONLY:
      * unlabeled record ids,
      * permitted per-id features (optional, passed in by the runner),
      * its own acquired-label history,
      * remaining budget,
      * request_label(id): a budget-enforcing label request.
  - The context holds a *bound request function* into the store, NOT the store
    object and NOT the id->label mapping. There is no attribute on the context
    that returns a hidden label.

LIMITATION (documented, not hidden): Python has no hard sandbox. A sampler that
deliberately reaches into closures/globals, or that the runner wrongly hands the
store to, could still cheat. Encapsulation here is a *correctness contract and a
leakage tripwire*, not a security boundary. The behavioral tests in
tests/test_isolation.py are the real guarantee: they mutate unacquired labels
and assert the sampler's trajectory is unchanged until a label is legitimately
requested.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np


class BudgetExhaustedError(RuntimeError):
    pass


class UnknownIdError(KeyError):
    pass


class AcquisitionContext:
    """Restricted, budget-enforcing view handed to a sampler.

    Parameters
    ----------
    pool_ids:
        Ordered list of acquisition-pool record ids (strings). Labels NOT included.
    request_fn:
        Callback (id) -> int that the store provides. It debits the budget and
        records the acquisition. The context wraps it so the sampler cannot call
        it past the budget or on unknown ids.
    budget:
        Total labels the sampler may acquire.
    features:
        Optional (n_pool, d) array aligned to `pool_ids` row-for-row. These are
        PERMITTED features (e.g. embeddings) — never labels.
    """

    def __init__(
        self,
        pool_ids: list[str],
        request_fn: Callable[[str], int],
        budget: int,
        features: Optional[np.ndarray] = None,
        sampler_features=None,
    ):
        if budget <= 0:
            raise ValueError("budget must be positive")
        self._pool_ids = [str(i) for i in pool_ids]
        self._pool_index = {rid: k for k, rid in enumerate(self._pool_ids)}
        self._request_fn = request_fn
        self._budget = int(budget)

        # A1: permitted features. Accept EITHER a raw ndarray (legacy) OR a
        # SamplerFeatures object (preferred). Reject anything exposing labels.
        if sampler_features is not None:
            from .features_view import SamplerFeatures  # local import (no cycle)
            if not isinstance(sampler_features, SamplerFeatures):
                raise TypeError("sampler_features must be a SamplerFeatures")
            self._sampler_features = sampler_features
            self._features = sampler_features.embeddings
        else:
            self._sampler_features = None
            self._features = features
            if features is not None and features.shape[0] != len(self._pool_ids):
                raise ValueError("features rows must align with pool_ids")

        # Guard: reject objects that carry gold labels (defensive A1 tripwire).
        for banned in ("y_pool", "y_test"):
            if hasattr(self._features, banned):
                raise TypeError(f"features must not expose {banned!r} (A1)")

        # Sampler-visible acquired history (its own requests only).
        self._acquired: dict[str, int] = {}
        self._order: list[str] = []

    # ---------- what the sampler may read ----------
    @property
    def budget(self) -> int:
        return self._budget

    @property
    def remaining_budget(self) -> int:
        return self._budget - len(self._acquired)

    @property
    def n_acquired(self) -> int:
        return len(self._acquired)

    def all_pool_ids(self) -> list[str]:
        """Every acquisition-pool id (labels NOT included)."""
        return list(self._pool_ids)

    def unlabeled_ids(self) -> list[str]:
        """Pool ids the sampler has not yet acquired."""
        return [i for i in self._pool_ids if i not in self._acquired]

    def features(self) -> Optional[np.ndarray]:
        """Permitted features aligned to all_pool_ids() (or None). Read-only."""
        return self._features

    def sampler_features(self):
        """The SamplerFeatures object (A1), if one was provided; else None."""
        return self._sampler_features

    def feature_for(self, record_id: str) -> np.ndarray:
        if self._features is None:
            raise ValueError("no features were provided to this context")
        record_id = str(record_id)
        if record_id not in self._pool_index:
            raise UnknownIdError(record_id)
        return self._features[self._pool_index[record_id]]

    def acquired_items(self) -> list[tuple[str, int]]:
        """The sampler's OWN acquisitions as (id, label), in order."""
        return [(i, self._acquired[i]) for i in self._order]

    def acquired_ids(self) -> list[str]:
        return list(self._order)

    def acquired_labels(self) -> np.ndarray:
        return np.array([self._acquired[i] for i in self._order], dtype=int)

    # ---------- the ONLY way to obtain a label ----------
    def request_label(self, record_id: str) -> int:
        record_id = str(record_id)
        if record_id not in self._pool_index:
            raise UnknownIdError(f"id {record_id!r} not in acquisition pool")
        if record_id in self._acquired:
            # cached: no re-charge, no new store call
            return self._acquired[record_id]
        if self.remaining_budget <= 0:
            raise BudgetExhaustedError(
                f"budget {self._budget} exhausted ({self.n_acquired} acquired)"
            )
        y = int(self._request_fn(record_id))  # store debits + records here
        self._acquired[record_id] = y
        self._order.append(record_id)
        return y

    def request_labels(self, record_ids) -> list[int]:
        return [self.request_label(r) for r in record_ids]

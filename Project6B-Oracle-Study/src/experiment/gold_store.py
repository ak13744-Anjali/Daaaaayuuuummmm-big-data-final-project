"""GoldLabelStore — runner-owned authoritative gold-label store.

The store holds the complete train id->label mapping. It
is NEVER passed to a sampler. The runner builds an AcquisitionContext bound to
`store.reveal`, so the sampler can request labels one at a time (budget-enforced)
but has no object/attribute exposing the full mapping.

The store independently tracks every reveal (id, label, order) so the runner can
reconcile the sampler's claimed acquisitions against ground truth and enforce the
budget authoritatively.

All labels here are SIMULATED GOLD LABELS — NOT LLM labels.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..data.schema import DatasetBundle
from ..sampling.context import AcquisitionContext

ORACLE_TAG = "SIMULATED GOLD-LABEL ORACLE — NOT LLM LABELING"


class BudgetViolationError(RuntimeError):
    pass


@dataclass
class GoldLabelStore:
    budget: int
    _id_to_label: dict[str, int] = field(default_factory=dict, repr=False)
    _revealed: dict[str, int] = field(default_factory=dict, repr=False)
    _order: list[str] = field(default_factory=list, repr=False)
    _reveal_calls: int = 0

    @classmethod
    def from_bundle(cls, bundle: DatasetBundle, budget: int) -> "GoldLabelStore":
        if budget <= 0:
            raise ValueError("budget must be positive")
        ids = bundle.train[bundle.id_col].astype(str).to_numpy()
        labels = bundle.train_labels_private().astype(int)
        return cls(budget=budget, _id_to_label={str(i): int(y) for i, y in zip(ids, labels)})

    # Bound callback handed to the context (NOT the store itself).
    def reveal(self, record_id: str) -> int:
        record_id = str(record_id)
        if record_id not in self._id_to_label:
            raise KeyError(record_id)
        if record_id in self._revealed:
            return self._revealed[record_id]  # idempotent, no re-charge
        if len(self._revealed) >= self.budget:
            raise BudgetViolationError(
                f"reveal beyond budget {self.budget} (store-enforced)"
            )
        y = self._id_to_label[record_id]
        self._revealed[record_id] = y
        self._order.append(record_id)
        self._reveal_calls += 1
        return y

    def make_context(self, pool_ids, features=None, sampler_features=None) -> AcquisitionContext:
        """Create the restricted context a sampler receives.

        The closure handed to the context does NOT capture `self` or the bound
        method `self.reveal` (either would expose `__self__ -> store ->
        _id_to_label`). Instead it captures:
          - a LOOKUP function that returns one label by id (closing over the
            label dict but not the store object),
          - the store's small mutable reveal-tracking state by reference, so the
            store's own budget accounting stays authoritative.
        A sampler walking `request_fn.__closure__` therefore cannot reach the
        store object. (It could still reach the label dict `_labels` via the
        lookup closure cell — so this is reduced-surface, in-process
        architectural isolation, NOT a sandbox. The behavioral isolation tests
        remain the real guarantee; the peeking positive-control test asserts the
        store object itself is unreachable through the callback.)
        """
        labels = self._id_to_label          # dict, not the store
        revealed = self._revealed           # shared mutable state (by reference)
        order = self._order
        budget = self.budget

        def request_fn(record_id: str) -> int:
            record_id = str(record_id)
            if record_id not in labels:
                raise KeyError(record_id)
            if record_id in revealed:
                return revealed[record_id]
            if len(revealed) >= budget:
                raise BudgetViolationError(f"reveal beyond budget {budget}")
            y = labels[record_id]
            revealed[record_id] = y
            order.append(record_id)
            return y

        return AcquisitionContext(
            pool_ids=list(pool_ids),
            request_fn=request_fn,
            budget=budget,
            features=features,
            sampler_features=sampler_features,
        )

    # ---- runner-side reconciliation (authoritative) ----
    def revealed_ids(self) -> list[str]:
        return list(self._order)

    def revealed_labels(self) -> np.ndarray:
        return np.array([self._revealed[i] for i in self._order], dtype=int)

    @property
    def n_revealed(self) -> int:
        return len(self._revealed)

    @property
    def reveal_calls(self) -> int:
        # Derived from the reveal order so it is correct whether labels were
        # revealed via store.reveal() or via the context closure (which shares
        # the same _revealed/_order state by reference).
        return len(self._order)

    def stats(self) -> dict:
        labels = self.revealed_labels()
        n_pos = int((labels == 1).sum()) if labels.size else 0
        return {
            "oracle": ORACLE_TAG,
            "budget": self.budget,
            "n_revealed": self.n_revealed,
            "reveal_calls": self.reveal_calls,
            "positives_found": n_pos,
            "negatives_found": int(self.n_revealed - n_pos),
        }

    # ---- retrospective analysis ONLY (matched controls); never in sampler path ----
    def label_of(self, record_id: str) -> int:
        """Direct label lookup for analysis-only controls (Part D).

        This bypasses the budget and MUST NOT be called from any sampler or
        acquisition code path. It exists so retrospective matched-composition
        controls can draw labeled examples from the pool.
        """
        return self._id_to_label[str(record_id)]

    def pool_labels_for_analysis(self) -> dict[str, int]:
        """Full mapping for retrospective controls ONLY (Part D/E)."""
        return dict(self._id_to_label)

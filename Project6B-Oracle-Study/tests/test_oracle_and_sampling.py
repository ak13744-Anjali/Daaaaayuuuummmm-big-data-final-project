"""Context + sampler: reproducibility, uniqueness, budget, nestedness."""
import numpy as np
import pytest

from src.data.loaders import make_synthetic_fixture
from src.experiment.gold_store import GoldLabelStore, BudgetViolationError
from src.sampling.context import BudgetExhaustedError, UnknownIdError
from src.sampling.random_sampler import RandomSampler


def _store_ctx(budget=50, prev=0.1, seed=0):
    b = make_synthetic_fixture(n=1000, prevalence=prev, seed=seed)
    store = GoldLabelStore.from_bundle(b, budget=budget)
    ids = b.train["id"].astype(str).tolist()
    return store, store.make_context(ids), b


def test_random_reproducible():
    _, c1, _ = _store_ctx()
    _, c2, _ = _store_ctx()
    r1 = RandomSampler(seed=42).acquire(c1)
    r2 = RandomSampler(seed=42).acquire(c2)
    assert r1.acquired_ids == r2.acquired_ids


def test_random_different_seeds_differ():
    _, c1, _ = _store_ctx()
    _, c2, _ = _store_ctx()
    r1 = RandomSampler(seed=1).acquire(c1)
    r2 = RandomSampler(seed=2).acquire(c2)
    assert r1.acquired_ids != r2.acquired_ids


def test_selected_ids_unique():
    _, c, _ = _store_ctx(budget=200)
    r = RandomSampler(seed=0).acquire(c)
    assert len(r.acquired_ids) == len(set(r.acquired_ids))


def test_budget_enforced_exactly_in_context_and_store():
    store, c, _ = _store_ctx(budget=37)
    r = RandomSampler(seed=0).acquire(c)
    assert r.n_acquired == 37
    assert c.remaining_budget == 0
    assert store.n_revealed == 37  # store-side reconciliation
    assert store.reveal_calls == 37


def test_context_budget_cannot_be_exceeded():
    _, c, _ = _store_ctx(budget=3)
    ids = c.all_pool_ids()[:10]
    for i in ids[:3]:
        c.request_label(i)
    with pytest.raises(BudgetExhaustedError):
        c.request_label(ids[3])


def test_store_independently_enforces_budget():
    """Even calling the store's reveal directly can't exceed the budget."""
    store, _, _ = _store_ctx(budget=2)
    ids = list(store._id_to_label.keys())  # test-only inspection
    store.reveal(ids[0])
    store.reveal(ids[1])
    with pytest.raises(BudgetViolationError):
        store.reveal(ids[2])


def test_no_double_count_on_recall():
    store, c, _ = _store_ctx(budget=5)
    ids = c.all_pool_ids()
    y1 = c.request_label(ids[0])
    y2 = c.request_label(ids[0])  # re-request same id
    assert y1 == y2
    assert c.n_acquired == 1
    assert store.reveal_calls == 1  # store not re-charged either


def test_unknown_id_rejected():
    _, c, _ = _store_ctx(budget=5)
    with pytest.raises(UnknownIdError):
        c.request_label("does-not-exist")


def test_context_exposes_no_label_mapping():
    """The context must not expose any attribute returning hidden labels."""
    _, c, _ = _store_ctx(budget=5)
    public = [a for a in dir(c) if not a.startswith("_")]
    for banned in ("labels", "y", "all_labels", "gold", "id_to_label", "store"):
        assert banned not in public
    # The methods it DOES expose return ids/features/own-history only.
    assert "request_label" in public
    assert "unlabeled_ids" in public


def test_random_nested_across_budgets():
    """Random acquisition at budget B is a prefix of budget B' (B<B')."""
    b = make_synthetic_fixture(n=1000, prevalence=0.1, seed=0)
    ids = b.train["id"].astype(str).tolist()
    s100 = GoldLabelStore.from_bundle(b, budget=100)
    s250 = GoldLabelStore.from_bundle(b, budget=250)
    r100 = RandomSampler(seed=7).acquire(s100.make_context(ids))
    r250 = RandomSampler(seed=7).acquire(s250.make_context(ids))
    assert r250.acquired_ids[:100] == r100.acquired_ids  # nested prefix


def test_positives_found_matches_true_labels():
    store, c, bundle = _store_ctx(budget=100, prev=0.2)
    r = RandomSampler(seed=0).acquire(c)
    truth = dict(zip(bundle.train["id"].astype(str), bundle.train["label"].astype(int)))
    assert r.positives_found == sum(truth[i] for i in r.acquired_ids)

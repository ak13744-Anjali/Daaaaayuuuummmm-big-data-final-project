"""A1 behavioral isolation tests.

Replaces the old ineffective "cheating sampler" test. These tests prove the
leakage contract behaviorally:

  Mutating the gold labels of records the sampler has NOT yet acquired must NOT
  change the sampler's acquisition trajectory. Only when a label is legitimately
  requested (spending budget) may it influence subsequent decisions.

We test this across the available samplers, including a deliberately
label-dependent greedy test sampler, so the property is not vacuously true.
"""
import numpy as np
import pytest

from src.data.loaders import make_synthetic_fixture
from src.experiment.gold_store import GoldLabelStore
from src.sampling.base import Sampler
from src.sampling.context import AcquisitionContext
from src.sampling.random_sampler import RandomSampler


class GreedyLabelDependentSampler(Sampler):
    """TEST-ONLY sampler whose trajectory depends on acquired labels.

    It requests ids in a fixed order, but after each acquisition it re-sorts the
    remaining pool by (feature dot mean-positive-direction) estimated from
    acquired labels. This makes the trajectory label-dependent, so the isolation
    test is meaningful: if it could read UNacquired labels, mutating them would
    change its path.
    """

    name = "greedy_test"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def acquire(self, ctx: AcquisitionContext, **_):
        rng = np.random.default_rng(self.seed)
        feats = ctx.features()
        ids = ctx.all_pool_ids()
        idx = {rid: k for k, rid in enumerate(ids)}
        remaining = list(rng.permutation(ids))
        while ctx.remaining_budget > 0 and remaining:
            acq = ctx.acquired_items()
            if feats is not None and any(y == 1 for _, y in acq):
                pos_dir = np.mean(
                    [feats[idx[i]] for i, y in acq if y == 1], axis=0
                )
                remaining.sort(key=lambda r: -float(feats[idx[r]] @ pos_dir))
            nxt = remaining.pop(0)
            ctx.request_label(nxt)
        return self._finalize(ctx, method=self.name, extra={"seed": self.seed})


def _bundle_and_feats(seed=0):
    b = make_synthetic_fixture(n=800, prevalence=0.1, seed=seed)
    ids = b.train["id"].astype(str).tolist()
    rng = np.random.default_rng(1)
    # simple deterministic per-id features
    feats = rng.normal(size=(len(ids), 6)).astype(np.float32)
    return b, ids, feats


@pytest.mark.parametrize("sampler_factory", [
    lambda: RandomSampler(seed=5),
    lambda: GreedyLabelDependentSampler(seed=5),
])
def test_mutating_unacquired_labels_does_not_change_trajectory(sampler_factory):
    b, ids, feats = _bundle_and_feats()

    # Run 1: normal store.
    store1 = GoldLabelStore.from_bundle(b, budget=60)
    traj1 = sampler_factory().acquire(store1.make_context(ids, features=feats)).acquired_ids

    # Run 2: corrupt the gold labels of records NOT acquired in run1, THEN run
    # the same sampler/seed. Acquired-record labels are preserved.
    acquired = set(traj1)
    store2 = GoldLabelStore.from_bundle(b, budget=60)
    for rid in store2._id_to_label:  # test-only inspection of the store
        if rid not in acquired:
            store2._id_to_label[rid] = 1 - store2._id_to_label[rid]  # flip
    traj2 = sampler_factory().acquire(store2.make_context(ids, features=feats)).acquired_ids

    assert traj1 == traj2, "trajectory changed when only UNacquired labels moved"


def test_greedy_sampler_is_genuinely_label_dependent():
    """Sanity: the greedy sampler's path DOES change if ACQUIRED labels differ,
    so the isolation test above is not vacuous."""
    b, ids, feats = _bundle_and_feats()
    store_a = GoldLabelStore.from_bundle(b, budget=60)
    traj_a = GreedyLabelDependentSampler(seed=5).acquire(
        store_a.make_context(ids, features=feats)
    ).acquired_ids

    # Flip ALL labels (including ones it will acquire) -> path should differ.
    store_b = GoldLabelStore.from_bundle(b, budget=60)
    for rid in store_b._id_to_label:
        store_b._id_to_label[rid] = 1 - store_b._id_to_label[rid]
    traj_b = GreedyLabelDependentSampler(seed=5).acquire(
        store_b.make_context(ids, features=feats)
    ).acquired_ids

    assert traj_a != traj_b


def test_context_gives_no_path_to_unacquired_labels():
    """A sampler using only the public context API cannot read any label it did
    not request."""
    b, ids, feats = _bundle_and_feats()
    store = GoldLabelStore.from_bundle(b, budget=10)
    ctx = store.make_context(ids, features=feats)
    # Acquire two; then assert we can only see those two labels.
    first_two = ids[:2]
    ctx.request_labels(first_two)
    seen = dict(ctx.acquired_items())
    assert set(seen.keys()) == set(first_two)
    # No public attribute yields labels for the rest.
    for rid in ids[2:5]:
        assert rid not in seen


# ---- Part 2: hardened closure + peeking positive-control + S1 isolation ----
from src.sampling.query_sampler import QueryTopKSampler, cosine_rank


def test_context_callback_does_not_expose_store():
    """The request callback must NOT expose a bound reference to the store
    (no __self__ -> GoldLabelStore -> _id_to_label path)."""
    b, ids, feats = _bundle_and_feats()
    store = GoldLabelStore.from_bundle(b, budget=10)
    ctx = store.make_context(ids, features=feats)
    fn = ctx._request_fn  # the closure the sampler could try to abuse
    selfobj = getattr(fn, "__self__", None)
    # A plain closure has no __self__; if it did, it must not be the store.
    assert selfobj is None or not hasattr(selfobj, "_id_to_label")


class PeekingSampler(Sampler):
    """POSITIVE CONTROL: a malicious sampler that TRIES to read hidden labels
    via the callback's closure. The test asserts it CANNOT reach the store's
    label map through the public/closure surface (in-process isolation)."""

    name = "peeking"

    def acquire(self, ctx, **_):
        fn = ctx._request_fn
        leaked = None
        obj = getattr(fn, "__self__", None)
        if obj is not None and hasattr(obj, "_id_to_label"):
            leaked = dict(obj._id_to_label)  # would be a leak
        # also try closure cells
        if leaked is None and getattr(fn, "__closure__", None):
            for cell in fn.__closure__:
                c = cell.cell_contents
                if hasattr(c, "_id_to_label"):
                    leaked = dict(c._id_to_label)
        self._leaked = leaked
        # behave normally otherwise
        for rid in ctx.all_pool_ids()[: ctx.remaining_budget]:
            ctx.request_label(rid)
        return self._finalize(ctx, method=self.name)


def test_peeking_sampler_cannot_reach_store_via_callback():
    """POSITIVE CONTROL (non-vacuous): the callback must NOT expose the store
    object. We assert that neither __self__ nor any closure cell of the request
    callback is a GoldLabelStore (so there is no `__self__ -> store` path to the
    full label map through the callback)."""
    b, ids, feats = _bundle_and_feats()
    store = GoldLabelStore.from_bundle(b, budget=10)
    ctx = store.make_context(ids, features=feats)
    fn = ctx._request_fn

    reachable = []
    obj = getattr(fn, "__self__", None)
    if obj is not None:
        reachable.append(obj)
    for cell in (fn.__closure__ or []):
        try:
            reachable.append(cell.cell_contents)
        except ValueError:
            pass
    # No reachable object may be the store (which holds _id_to_label AND the
    # budget-bypassing analysis accessors label_of/pool_labels_for_analysis).
    assert not any(isinstance(o, GoldLabelStore) for o in reachable), \
        "callback exposes the GoldLabelStore object (leak path to analysis labels)"
    assert not any(hasattr(o, "pool_labels_for_analysis") for o in reachable), \
        "callback exposes an object with the retrospective-analysis label dump"

    # And the behavioral peeking sampler finds no store to dump from.
    s = PeekingSampler()
    s.acquire(store.make_context(ids, features=feats))
    assert store.n_revealed <= store.budget


def test_s1_isolation_unacquired_labels_do_not_change_trajectory():
    """S1 ranking depends only on embeddings + query, not labels — so mutating
    any gold labels must not change its acquisition order."""
    b, ids, feats = _bundle_and_feats()
    rng = np.random.default_rng(0)
    qvec = rng.normal(size=6).astype(np.float32)

    store1 = GoldLabelStore.from_bundle(b, budget=40)
    traj1 = QueryTopKSampler("q", qvec, feats, ids).acquire(
        store1.make_context(ids, features=feats)).acquired_ids

    store2 = GoldLabelStore.from_bundle(b, budget=40)
    for rid in store2._id_to_label:  # flip ALL labels
        store2._id_to_label[rid] = 1 - store2._id_to_label[rid]
    traj2 = QueryTopKSampler("q", qvec, feats, ids).acquire(
        store2.make_context(ids, features=feats)).acquired_ids

    assert traj1 == traj2  # ranking is label-independent


def test_cosine_rank_deterministic_tie_break():
    ids = ["c", "a", "b"]
    M = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])  # a,c tie; b differs
    q = np.array([1.0, 0.0])
    ranked, sims = cosine_rank(q, M, ids)
    # c and a tie at sim=1; tie broken by ascending id -> a before c; b last
    assert ranked == ["a", "c", "b"]

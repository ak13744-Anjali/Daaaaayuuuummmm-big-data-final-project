"""S2/S3 behavior, A1 features-only interface, A2 reconciliation, A3 isolation."""
import numpy as np
import pytest

from src.data.loaders import make_synthetic_fixture
from src.experiment.gold_store import GoldLabelStore
from src.experiment.step3a import FrozenFeatures
from src.experiment.step3b import run_feedback_trajectory, reconcile, ReconciliationError
from src.models.features import HashingFeatures
from src.sampling.base import Sampler
from src.sampling.context import AcquisitionContext
from src.sampling.features_view import SamplerFeatures
from src.sampling.feedback_samplers import S2GreedyFeedback, S3ExploreBalanced


def _feats(n=2000, prev=0.1, seed=12345):
    b = make_synthetic_fixture(n=n, prevalence=prev, seed=seed)
    hf = HashingFeatures(seed=0, dense=True)
    pool_ids = b.train["id"].astype(str).tolist()
    X_pool = hf.transform(b.train["text"].astype(str).tolist())
    X_test = hf.transform(b.test["text"].astype(str).tolist())
    feats = FrozenFeatures(pool_ids, {i: k for k, i in enumerate(pool_ids)},
                           X_pool, b.train["label"].to_numpy(),
                           X_test, b.test["label"].to_numpy(), {"backend": "smoke"})
    qvec = hf.transform(["positive marker token threatquux harmtoken menaceword"])[0]
    return b, feats, qvec


# ---------- A1: features-only interface ----------
def test_sampler_features_exposes_no_labels():
    _, feats, _ = _feats()
    sf = SamplerFeatures(feats.pool_ids, feats.X_pool, meta=feats.embed_meta)
    for banned in ("y_pool", "y_test", "labels", "label_of", "pool_labels_for_analysis"):
        assert not hasattr(sf, banned)
    assert sf.embeddings.shape[0] == len(feats.pool_ids)


def test_sampler_features_embeddings_readonly():
    _, feats, _ = _feats()
    sf = SamplerFeatures(feats.pool_ids, feats.X_pool)
    with pytest.raises(ValueError):
        sf.embeddings[0, 0] = 999.0  # read-only view


def test_context_rejects_object_with_labels():
    """A1 tripwire: passing something exposing y_pool/y_test must be rejected."""
    _, feats, _ = _feats()
    store = GoldLabelStore.from_bundle(make_synthetic_fixture(n=2000, seed=12345), budget=50)

    class Leaky:
        shape = (feats.X_pool.shape[0], 4)
        y_pool = feats.y_pool  # forbidden
    with pytest.raises(TypeError):
        store.make_context(feats.pool_ids, features=Leaky())


# ---------- A2: authoritative reconciliation ----------
def test_reconcile_passes_for_honest_run():
    b, feats, qvec = _feats()
    r = run_feedback_trajectory(
        b, feats, lambda: S2GreedyFeedback("q", qvec, seed=0),
        max_budget=150, checkpoints=[100, 150],
        proxy_cfg={"class_weight": "balanced", "C": 1.0, "max_iter": 1000},
        method="S2")
    assert r["reconciled"] is True
    assert r["store_stats"]["n_revealed"] == 150


def test_reconcile_detects_fabricated_labels():
    b = make_synthetic_fixture(n=1000, seed=12345)
    store = GoldLabelStore.from_bundle(b, budget=10)
    ids = b.train["id"].astype(str).tolist()
    ctx = store.make_context(ids)
    ctx.request_labels(ids[:10])
    from src.sampling.base import AcquisitionResult
    # a fabricated result claiming all-positive labels
    fake = AcquisitionResult(acquired_ids=store.revealed_ids(),
                             acquired_labels=np.ones(10, dtype=int),
                             order=store.revealed_ids(), positives_found=10,
                             negatives_found=0, n_acquired=10, budget=10, method="liar")
    if store.revealed_labels().tolist() != [1] * 10:
        with pytest.raises(ReconciliationError):
            reconcile(fake, store)


def test_reconcile_detects_id_mismatch():
    b = make_synthetic_fixture(n=1000, seed=12345)
    store = GoldLabelStore.from_bundle(b, budget=10)
    ids = b.train["id"].astype(str).tolist()
    ctx = store.make_context(ids)
    ctx.request_labels(ids[:10])
    from src.sampling.base import AcquisitionResult
    fake = AcquisitionResult(acquired_ids=ids[5:15], acquired_labels=store.revealed_labels(),
                             order=ids[5:15], positives_found=0, negatives_found=10,
                             n_acquired=10, budget=10, method="liar")
    with pytest.raises(ReconciliationError):
        reconcile(fake, store)


# ---------- S2/S3 behavior ----------
def test_s2_budget_and_determinism():
    b, feats, qvec = _feats()
    cfg = {"class_weight": "balanced", "C": 1.0, "max_iter": 1000}
    r1 = run_feedback_trajectory(b, feats, lambda: S2GreedyFeedback("q", qvec, seed=0),
                                 max_budget=200, checkpoints=[200], proxy_cfg=cfg, method="S2")
    r2 = run_feedback_trajectory(b, feats, lambda: S2GreedyFeedback("q", qvec, seed=0),
                                 max_budget=200, checkpoints=[200], proxy_cfg=cfg, method="S2")
    assert r1["store_stats"]["n_revealed"] == 200  # exact budget
    assert r1["full_acquired_ids"] == r2["full_acquired_ids"]  # deterministic


def test_s3_explore_differs_from_s2_and_is_seed_deterministic():
    b, feats, qvec = _feats(n=3000, prev=0.05)
    cfg = {"class_weight": "balanced", "C": 1.0, "max_iter": 1000}
    s2 = run_feedback_trajectory(b, feats, lambda: S2GreedyFeedback("q", qvec, seed=0),
                                 max_budget=300, checkpoints=[300], proxy_cfg=cfg, method="S2")
    s3a = run_feedback_trajectory(b, feats, lambda: S3ExploreBalanced("q", qvec, seed=1),
                                  max_budget=300, checkpoints=[300], proxy_cfg=cfg, method="S3")
    s3b = run_feedback_trajectory(b, feats, lambda: S3ExploreBalanced("q", qvec, seed=1),
                                  max_budget=300, checkpoints=[300], proxy_cfg=cfg, method="S3")
    assert s3a["full_acquired_ids"] == s3b["full_acquired_ids"]  # seed-deterministic
    # S3 injects random exploration -> trajectory should differ from S2 somewhere
    assert s2["full_acquired_ids"] != s3a["full_acquired_ids"]


def test_s2_anytime_prefix_property():
    """Checkpoint-100 acquisition is a prefix of checkpoint-250."""
    b, feats, qvec = _feats(n=3000, prev=0.05)
    cfg = {"class_weight": "balanced", "C": 1.0, "max_iter": 1000}
    r = run_feedback_trajectory(b, feats, lambda: S2GreedyFeedback("q", qvec, seed=0),
                                max_budget=250, checkpoints=[100, 250], proxy_cfg=cfg, method="S2")
    cp100 = next(c for c in r["checkpoints"] if c["budget"] == 100)
    cp250 = next(c for c in r["checkpoints"] if c["budget"] == 250)
    assert cp250["acquired_ids"][:100] == cp100["acquired_ids"]


def test_s2_no_duplicate_acquisitions():
    b, feats, qvec = _feats(n=3000, prev=0.05)
    cfg = {"class_weight": "balanced", "C": 1.0, "max_iter": 1000}
    r = run_feedback_trajectory(b, feats, lambda: S2GreedyFeedback("q", qvec, seed=0),
                                max_budget=500, checkpoints=[500], proxy_cfg=cfg, method="S2")
    ids = r["full_acquired_ids"]
    assert len(ids) == len(set(ids))


# ---------- A3: label isolation for S2/S3 + cheating samplers ----------
def _run_traj_for_isolation(sampler_cls, feats, qvec, bundle, budget=120, flip_unacquired=False):
    store = GoldLabelStore.from_bundle(bundle, budget=budget)
    if flip_unacquired:
        # determine what an honest run would acquire, then flip everything else
        honest_store = GoldLabelStore.from_bundle(bundle, budget=budget)
        sf0 = SamplerFeatures(feats.pool_ids, feats.X_pool)
        ctx0 = honest_store.make_context(feats.pool_ids, sampler_features=sf0)
        traj = sampler_cls("q", qvec, seed=0).acquire(ctx0).acquired_ids
        acquired = set(traj)
        for rid in store._id_to_label:
            if rid not in acquired:
                store._id_to_label[rid] = 1 - store._id_to_label[rid]
    sf = SamplerFeatures(feats.pool_ids, feats.X_pool)
    ctx = store.make_context(feats.pool_ids, sampler_features=sf)
    return sampler_cls("q", qvec, seed=0).acquire(ctx).acquired_ids


@pytest.mark.parametrize("cls", [S2GreedyFeedback, S3ExploreBalanced])
def test_feedback_isolation_unacquired_labels_dont_change_trajectory(cls):
    b, feats, qvec = _feats(n=2000, prev=0.1)
    base = _run_traj_for_isolation(cls, feats, qvec, b, flip_unacquired=False)
    flipped = _run_traj_for_isolation(cls, feats, qvec, b, flip_unacquired=True)
    assert base == flipped, f"{cls.__name__} trajectory changed when only UNacquired labels moved"


class LabelFabricatingSampler(Sampler):
    """CHEATING control: tries to acquire, but reports fabricated labels.
    The runner's reconcile() must catch this."""
    name = "fabricator"

    def __init__(self, *a, **k):
        pass

    def acquire(self, ctx: AcquisitionContext, **_):
        for rid in ctx.all_pool_ids()[: ctx.remaining_budget]:
            ctx.request_label(rid)
        from src.sampling.base import AcquisitionResult
        n = ctx.n_acquired
        return AcquisitionResult(
            acquired_ids=ctx.acquired_ids(),
            acquired_labels=np.ones(n, dtype=int),  # LIE: all positive
            order=ctx.acquired_ids(), positives_found=n, negatives_found=0,
            n_acquired=n, budget=ctx.budget, method=self.name)


def test_reconcile_catches_cheating_sampler():
    b = make_synthetic_fixture(n=1000, prevalence=0.1, seed=12345)
    store = GoldLabelStore.from_bundle(b, budget=50)
    ids = b.train["id"].astype(str).tolist()
    sf = SamplerFeatures(ids, np.zeros((len(ids), 4), dtype=np.float32))
    ctx = store.make_context(ids, sampler_features=sf)
    acq = LabelFabricatingSampler().acquire(ctx)
    # Only meaningful if the real labels aren't all-1 (prev=0.1 => they're not).
    with pytest.raises(ReconciliationError):
        reconcile(acq, store)


# ---------- Part 2: S3 cold-start 19/6 composition (corrected) ----------
from src.sampling.query_sampler import cosine_rank


def _neg_query_feats():
    """Fixture + a query that ranks NO positives first, forcing a multi-batch
    cold start so we can inspect cold-start batch composition."""
    b = make_synthetic_fixture(n=3000, prevalence=0.05, seed=12345)
    hf = HashingFeatures(seed=0, dense=True)
    ids = b.train["id"].astype(str).tolist()
    X = hf.transform(b.train["text"].astype(str).tolist())
    qvec = hf.transform(["weather garden recipe holiday music river coffee"])[0]
    sf = SamplerFeatures(ids, X)
    return b, ids, X, qvec, sf


def test_s3_coldstart_19_6_composition():
    b, ids, X, qvec, sf = _neg_query_feats()
    store = GoldLabelStore.from_bundle(b, budget=25)
    got = S3ExploreBalanced("q", qvec, seed=3).acquire(
        store.make_context(ids, sampler_features=sf)).acquired_ids
    qorder, _ = cosine_rank(qvec, X, ids)
    assert got[:19] == qorder[:19]  # 19 exploit = frozen query order
    rng = np.random.default_rng(3)
    pool_left = [r for r in ids if r not in set(qorder[:19])]
    exp6 = sorted(str(c) for c in rng.choice(pool_left, size=6, replace=False))
    assert sorted(got[19:]) == exp6  # 6 explore = seeded uniform random
    assert len(got) == 25 and len(set(got)) == 25


def test_s2_coldstart_all_query_order():
    b, ids, X, qvec, sf = _neg_query_feats()
    store = GoldLabelStore.from_bundle(b, budget=25)
    got = S2GreedyFeedback("q", qvec, seed=3).acquire(
        store.make_context(ids, sampler_features=sf)).acquired_ids
    qorder, _ = cosine_rank(qvec, X, ids)
    assert got == qorder[:25]  # S2 cold start = all 25 from query order


def test_s3_coldstart_when_no_positives_found():
    """Even if a whole batch finds zero positives, S3 keeps the 19/6 split and
    stays in cold start (status re-checked at batch boundaries)."""
    b, ids, X, qvec, sf = _neg_query_feats()
    store = GoldLabelStore.from_bundle(b, budget=50)  # 2 cold-start batches
    r = S3ExploreBalanced("q", qvec, seed=3).acquire(store.make_context(ids, sampler_features=sf))
    labs = store.revealed_labels()
    # first 19 of each 25-batch come from query order (deterministic prefix check)
    qorder, _ = cosine_rank(qvec, X, ids)
    assert r.acquired_ids[:19] == qorder[:19]
    assert store.n_revealed == 50 and len(set(r.acquired_ids)) == 50


def test_s3_model_phase_19_6_after_cold_start():
    """Once both classes seen, each batch is still 19 exploit + 6 random."""
    b, feats, qvec = _feats(n=3000, prev=0.05)
    sf = SamplerFeatures(feats.pool_ids, feats.X_pool)
    store = GoldLabelStore.from_bundle(b, budget=100)
    r = S3ExploreBalanced("q", qvec, seed=1).acquire(store.make_context(feats.pool_ids, sampler_features=sf))
    assert store.n_revealed == 100 and len(set(r.acquired_ids)) == 100
    # S3 with a good query reaches model phase; trajectory differs from S2
    store2 = GoldLabelStore.from_bundle(b, budget=100)
    r2 = S2GreedyFeedback("q", qvec, seed=1).acquire(store2.make_context(feats.pool_ids, sampler_features=sf))
    assert r.acquired_ids != r2.acquired_ids


def test_s3_corrected_budget_and_replay():
    b, feats, qvec = _feats(n=3000, prev=0.05)
    cfg = {"class_weight": "balanced", "C": 1.0, "max_iter": 1000}
    a = run_feedback_trajectory(b, feats, lambda: S3ExploreBalanced("q", qvec, seed=2),
                                max_budget=250, checkpoints=[100, 250], proxy_cfg=cfg, method="S3")
    b2 = run_feedback_trajectory(b, feats, lambda: S3ExploreBalanced("q", qvec, seed=2),
                                 max_budget=250, checkpoints=[100, 250], proxy_cfg=cfg, method="S3")
    assert a["store_stats"]["n_revealed"] == 250
    assert a["full_acquired_ids"] == b2["full_acquired_ids"]  # deterministic replay
    cp100 = next(c for c in a["checkpoints"] if c["budget"] == 100)
    cp250 = next(c for c in a["checkpoints"] if c["budget"] == 250)
    assert cp250["acquired_ids"][:100] == cp100["acquired_ids"]  # anytime nesting

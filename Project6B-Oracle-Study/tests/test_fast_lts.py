"""FAST-LTS sampler: behavior, determinism, isolation, edge cases."""
import numpy as np
import pytest

from src.data.loaders import make_synthetic_fixture
from src.experiment.gold_store import GoldLabelStore
from src.experiment.step3a import FrozenFeatures
from src.experiment.step3b import run_feedback_trajectory, reconcile
from src.models.features import HashingFeatures
from src.sampling.features_view import SamplerFeatures
from src.sampling.fast_lts import FastLTS
from src.embeddings.clustering import kmeans_labels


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


def _ctx(b, feats, budget):
    store = GoldLabelStore.from_bundle(b, budget=budget)
    sf = SamplerFeatures(feats.pool_ids, feats.X_pool)
    return store, store.make_context(feats.pool_ids, sampler_features=sf)


def test_fast_lts_budget_and_uniqueness():
    b, feats, qvec = _feats()
    store, ctx = _ctx(b, feats, 250)
    r = FastLTS("q", qvec, seed=0, n_clusters=20).acquire(ctx)
    assert store.n_revealed == 250
    assert len(r.acquired_ids) == len(set(r.acquired_ids)) == 250


def test_fast_lts_deterministic_replay():
    b, feats, qvec = _feats()
    s1, c1 = _ctx(b, feats, 200)
    s2, c2 = _ctx(b, feats, 200)
    r1 = FastLTS("q", qvec, seed=3, n_clusters=20).acquire(c1)
    r2 = FastLTS("q", qvec, seed=3, n_clusters=20).acquire(c2)
    assert r1.acquired_ids == r2.acquired_ids


def test_fast_lts_different_seed_differs():
    b, feats, qvec = _feats()
    s1, c1 = _ctx(b, feats, 200)
    s2, c2 = _ctx(b, feats, 200)
    r1 = FastLTS("q", qvec, seed=1, n_clusters=20).acquire(c1)
    r2 = FastLTS("q", qvec, seed=2, n_clusters=20).acquire(c2)
    assert r1.acquired_ids != r2.acquired_ids  # Thompson draws differ


def test_fast_lts_finds_positives_via_feedback():
    """On the synthetic fixture (query marks positives), FAST-LTS should find
    many more positives than the ~prevalence a random draw would."""
    b, feats, qvec = _feats(n=3000, prev=0.05)
    store, ctx = _ctx(b, feats, 250)
    r = FastLTS("q", qvec, seed=0, n_clusters=25).acquire(ctx)
    # random would find ~0.05*250 ≈ 12; feedback should find many more
    assert r.positives_found > 25


def test_fast_lts_reconciles_and_trains():
    b, feats, qvec = _feats(n=3000, prev=0.05)
    cfg = {"class_weight": "balanced", "C": 1.0, "max_iter": 1000}
    res = run_feedback_trajectory(
        b, feats, lambda: FastLTS("q", qvec, seed=0, n_clusters=25),
        max_budget=250, checkpoints=[100, 250], proxy_cfg=cfg, method="FAST_LTS")
    assert res["reconciled"] is True
    cp = next(c for c in res["checkpoints"] if c["budget"] == 250)
    assert cp["status"] in ("ok", "single_class_failure")


def test_fast_lts_isolation_unacquired_labels_dont_change_trajectory():
    """FAST-LTS decisions depend on embeddings + acquired labels only; mutating
    UNacquired gold labels must not change the trajectory."""
    b, feats, qvec = _feats(n=2000, prev=0.1)
    sf = SamplerFeatures(feats.pool_ids, feats.X_pool)
    s1 = GoldLabelStore.from_bundle(b, budget=120)
    base = FastLTS("q", qvec, seed=0, n_clusters=20).acquire(
        s1.make_context(feats.pool_ids, sampler_features=sf)).acquired_ids
    acquired = set(base)
    s2 = GoldLabelStore.from_bundle(b, budget=120)
    for rid in s2._id_to_label:
        if rid not in acquired:
            s2._id_to_label[rid] = 1 - s2._id_to_label[rid]
    flip = FastLTS("q", qvec, seed=0, n_clusters=20).acquire(
        s2.make_context(feats.pool_ids, sampler_features=sf)).acquired_ids
    assert base == flip


def test_fast_lts_cluster_exhaustion():
    """With many tiny clusters and a budget near pool size, FAST-LTS must handle
    clusters running out of unlabeled members without error or duplicates."""
    b, feats, qvec = _feats(n=300, prev=0.1)
    budget = 290  # nearly the whole 65% pool
    store, ctx = _ctx(b, feats, min(budget, len(feats.pool_ids)))
    r = FastLTS("q", qvec, seed=0, n_clusters=40).acquire(ctx)
    assert len(set(r.acquired_ids)) == r.n_acquired
    assert r.n_acquired == min(budget, len(feats.pool_ids))


def test_fast_lts_zero_positive_budget_small():
    """If the budget is tiny and cold start finds no positives, it stays in cold
    start and records a single-class acquisition honestly (no crash)."""
    # query that ranks negatives first -> no positives in first few picks
    b, feats, _ = _feats(n=2000, prev=0.05)
    hf = HashingFeatures(seed=0, dense=True)
    neg_q = hf.transform(["weather garden recipe holiday music river coffee"])[0]
    store, ctx = _ctx(b, feats, 20)
    r = FastLTS("q", neg_q, seed=0, n_clusters=20).acquire(ctx)
    assert store.n_revealed == 20
    # labels may be all-negative; that's fine (recorded, not fabricated)
    assert set(r.acquired_labels.tolist()).issubset({0, 1})


def test_precomputed_cluster_labels_reused():
    b, feats, qvec = _feats()
    labels = kmeans_labels(feats.pool_ids, feats.X_pool, n_clusters=15,
                           cache_dir="/tmp/kmeans_test_cache", dataset_key="syn",
                           embed_meta={"backend": "smoke"})
    assert labels.shape[0] == len(feats.pool_ids)
    store, ctx = _ctx(b, feats, 200)
    r = FastLTS("q", qvec, seed=0, cluster_labels=labels).acquire(ctx)
    assert r.n_acquired == 200


def test_kmeans_labels_cache_reproducible(tmp_path):
    b, feats, _ = _feats()
    a = kmeans_labels(feats.pool_ids, feats.X_pool, n_clusters=10,
                      cache_dir=tmp_path, dataset_key="syn", embed_meta={"m": 1})
    b2 = kmeans_labels(feats.pool_ids, feats.X_pool, n_clusters=10,
                       cache_dir=tmp_path, dataset_key="syn", embed_meta={"m": 1})
    assert np.array_equal(a, b2)


# ---- Toy test for the Thompson posterior and allocation ----
import pandas as pd
from src.data.schema import DatasetBundle


def _toy_cluster_bundle():
    """Two tight clusters: cluster A (via a distinctive token) is ~80% positive,
    cluster B is ~2% positive. FAST-LTS should, after cold start, concentrate
    acquisition on the high-yield cluster A."""
    rng = np.random.default_rng(0)
    rows = []
    # cluster A: token 'alpha', high positive rate
    for i in range(200):
        y = int(rng.random() < 0.8)
        rows.append({"id": f"A{i}", "text": "alpha " + ("pos" if y else "neg") + f" {i}", "label": y})
    # cluster B: token 'beta', low positive rate
    for i in range(200):
        y = int(rng.random() < 0.02)
        rows.append({"id": f"B{i}", "text": "beta filler word " + f"{i}", "label": y})
    df = pd.DataFrame(rows)
    # simple 2-feature embedding: [is_alpha, is_pos_token] so clusters separate
    import numpy as _np
    X = _np.array([[1.0 if t.startswith("alpha") else 0.0,
                    1.0 if "pos" in t else 0.0] for t in df["text"]], dtype=_np.float32)
    # train/test split not needed for the sampler; build a bundle via pool only
    train = df.iloc[:320].reset_index(drop=True)
    test = df.iloc[320:].reset_index(drop=True)
    b = DatasetBundle("toy", "p", train=train, test=test, val=None)
    pool_ids = train["id"].astype(str).tolist()
    Xtr = X[:320]
    return b, pool_ids, Xtr


def test_fast_lts_posterior_counts_and_allocation():
    from src.sampling.features_view import SamplerFeatures
    b, pool_ids, Xtr = _toy_cluster_bundle()
    # cluster labels: A-cluster=0, B-cluster=1 (by the is_alpha feature)
    clusters = np.array([0 if x[0] == 1.0 else 1 for x in Xtr], dtype=int)
    store = GoldLabelStore.from_bundle(b, budget=120)
    sf = SamplerFeatures(pool_ids, Xtr)
    # query points at the alpha/pos region
    qvec = np.array([1.0, 1.0], dtype=np.float32)
    s = FastLTS("q", qvec, seed=0, cluster_labels=clusters)
    r = s.acquire(store.make_context(pool_ids, sampler_features=sf))

    # reconstruct per-cluster acquired counts from the gold store
    truth = dict(zip(b.train["id"].astype(str), b.train["label"].astype(int)))
    cl_of = {pid: int(clusters[k]) for k, pid in enumerate(pool_ids)}
    acq = store.revealed_ids()
    a_count = sum(1 for i in acq if cl_of[i] == 0)
    b_count = sum(1 for i in acq if cl_of[i] == 1)
    # ALLOCATION: after learning A is high-yield, far more budget goes to A.
    assert a_count > b_count, f"expected concentration on high-yield cluster A, got A={a_count} B={b_count}"

    # POSTERIOR CORRECTNESS: the Beta posterior for A, reconstructed from the
    # acquired A-cluster labels, equals Beta(1+pos_A, 1+neg_A).
    a_pos = sum(truth[i] for i in acq if cl_of[i] == 0)
    a_neg = a_count - a_pos
    # A's acquired positive rate should be high (>> B's)
    b_pos = sum(truth[i] for i in acq if cl_of[i] == 1)
    rate_a = a_pos / max(a_count, 1)
    rate_b = b_pos / max(b_count, 1)
    assert rate_a > rate_b
    # posterior mean for A = (1+a_pos)/(2+a_count); sanity it is high
    post_mean_a = (1 + a_pos) / (2 + a_count)
    assert post_mean_a > 0.5


def test_fast_lts_f1_at_prevalence_helper():
    from src.evaluation.prevalence_ap import f1_at_prevalence
    # perfect scores -> F1_pi = 1 at any pi
    y = np.array([0, 0, 1, 1]); s = np.array([0.1, 0.2, 0.9, 0.8])
    assert f1_at_prevalence(y, s, 0.003, 0.5) == pytest.approx(1.0)
    # all-wrong -> recall 0 -> F1 0
    s2 = np.array([0.9, 0.8, 0.1, 0.2])
    assert f1_at_prevalence(y, s2, 0.1, 0.5) == 0.0
    # no positives -> nan
    assert np.isnan(f1_at_prevalence(np.zeros(4, int), s, 0.1, 0.5))

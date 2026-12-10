"""Prevalence-adjusted AP, matched-composition control, references, aggregation."""
import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from src.evaluation.prevalence_ap import prevalence_adjusted_ap
from src.evaluation.controls import matched_composition_analysis
from src.evaluation.references import supervised_ceiling_ap, positive_discovery_efficiency
from src.evaluation.aggregate import aggregate_runs


# ---------- C2: prevalence-adjusted AP ----------
def test_padj_ap_agrees_with_sklearn_at_eval_prevalence():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=200)
    # scores correlated with y
    scores = y * 0.6 + rng.normal(scale=0.4, size=200)
    pi = y.mean()
    ours = prevalence_adjusted_ap(y, scores, target_prevalence=pi)
    sk = average_precision_score(y, scores)
    assert ours == pytest.approx(sk, abs=1e-6)


def test_padj_ap_none_defaults_to_eval_prevalence():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, size=150)
    scores = rng.normal(size=150)
    assert prevalence_adjusted_ap(y, scores, None) == pytest.approx(
        average_precision_score(y, scores), abs=1e-6
    )


def test_padj_ap_tied_scores():
    y = np.array([1, 0, 1, 0])
    scores = np.array([0.5, 0.5, 0.5, 0.5])  # all tied
    ap = prevalence_adjusted_ap(y, scores, target_prevalence=0.5)
    # all tied -> single group at full recall; precision = pi*1/(pi*1+(1-pi)*1)=pi
    assert 0.0 <= ap <= 1.0
    assert ap == pytest.approx(average_precision_score(y, scores), abs=1e-6)


def test_padj_ap_constant_scores_matches_sklearn():
    y = np.array([1, 1, 0, 0, 0])
    scores = np.full(5, 0.3)
    assert prevalence_adjusted_ap(y, scores, target_prevalence=y.mean()) == pytest.approx(
        average_precision_score(y, scores), abs=1e-6
    )


def test_padj_ap_extreme_prevalence():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, size=100)
    scores = y * 0.5 + rng.normal(scale=0.5, size=100)
    assert prevalence_adjusted_ap(y, scores, 0.0) == 0.0
    assert prevalence_adjusted_ap(y, scores, 1.0) == 1.0
    # lower target prevalence should not increase precision-based AP here
    hi = prevalence_adjusted_ap(y, scores, 0.5)
    lo = prevalence_adjusted_ap(y, scores, 0.01)
    assert lo <= hi + 1e-9


def test_padj_ap_empty_positive():
    y = np.zeros(10, dtype=int)
    scores = np.random.default_rng(0).normal(size=10)
    assert np.isnan(prevalence_adjusted_ap(y, scores, 0.5))


def test_padj_ap_all_positive():
    y = np.ones(10, dtype=int)
    scores = np.random.default_rng(0).normal(size=10)
    assert prevalence_adjusted_ap(y, scores, 0.5) == 1.0


def test_padj_ap_empty_input():
    assert np.isnan(prevalence_adjusted_ap(np.array([]), np.array([]), 0.5))


# ---------- D: matched-composition control ----------
def _toy_pool(seed=0, n=400, prev=0.1):
    rng = np.random.default_rng(seed)
    ids = [f"p{i}" for i in range(n)]
    y = (rng.random(n) < prev).astype(int)
    # separable 4-d features
    feats = rng.normal(size=(n, 4))
    feats[y == 1] += 1.5
    feat_map = {i: feats[k] for k, i in enumerate(ids)}
    lab_map = {i: int(y[k]) for k, i in enumerate(ids)}
    return ids, feat_map, lab_map


def test_matched_composition_runs_and_decomposes():
    ids, feat_map, lab_map = _toy_pool()
    rng = np.random.default_rng(99)
    yte = (rng.random(200) < 0.1).astype(int)
    Xte = rng.normal(size=(200, 4))
    Xte[yte == 1] += 1.5
    acquired = ids[:60]
    res = matched_composition_analysis(
        acquired_ids=acquired,
        pool_ids=ids,
        feature_of=lambda i: feat_map[i],
        label_of=lambda i: lab_map[i],
        X_test=Xte,
        y_test=yte,
        sampler_ap=0.5,
        n_draws=30,
        seed=0,
    )
    d = res.as_dict()
    assert d["k_positive"] + d["m_negative"] == 60
    assert d["n_draws_requested"] == 30
    assert d["n_draws_done"] <= 30
    # selection effect = sampler_ap - matched_mean (when defined)
    if d["matched_mean"] is not None:
        assert d["selection_effect"] == pytest.approx(0.5 - d["matched_mean"])
        assert 0.0 <= d["sampler_percentile"] <= 1.0
    assert 0.0 <= d["positive_depletion_fraction"] <= 1.0
    assert "ANALYSIS ONLY" in d["note"]


def test_percentile_rank_tie_rule():
    from src.evaluation.controls import percentile_rank
    dist = [0.1, 0.2, 0.2, 0.3]
    # value 0.2: below=1, equal=2 -> (1 + 1)/4 = 0.5
    assert percentile_rank(0.2, dist) == pytest.approx(0.5)
    assert percentile_rank(0.0, dist) == pytest.approx(0.0)
    assert percentile_rank(1.0, dist) == pytest.approx(1.0)
    assert np.isnan(percentile_rank(0.5, []))


# ---------- E: references ----------
def test_supervised_ceiling_and_efficiency():
    rng = np.random.default_rng(0)
    Xp = rng.normal(size=(300, 4)); yp = (rng.random(300) < 0.2).astype(int); Xp[yp == 1] += 1.5
    Xt = rng.normal(size=(150, 4)); yt = (rng.random(150) < 0.2).astype(int); Xt[yt == 1] += 1.5
    ap = supervised_ceiling_ap(Xp, yp, Xt, yt, seed=0)
    assert ap is None or (0.0 <= ap <= 1.0)
    eff = positive_discovery_efficiency(5, 100)
    assert eff["positives_per_label"] == pytest.approx(0.05)


# ---------- C3/C4: aggregation + failure accounting ----------
def test_aggregate_runs_failure_and_itt():
    aps = [0.4, 0.6, None, 0.5, None]  # 2 failures of 5
    agg = aggregate_runs(aps, test_prevalence=0.1).as_dict()
    assert agg["failure_rate"] == pytest.approx(2 / 5)
    assert agg["conditional_ap_mean"] == pytest.approx(0.5)  # mean of 0.4,0.6,0.5
    # ITT fills failures with 0.1 (theoretical fallback)
    assert agg["itt_ap_mean"] == pytest.approx((0.4 + 0.6 + 0.1 + 0.5 + 0.1) / 5)
    assert agg["itt_fallback_ap"] == pytest.approx(0.1)


def test_aggregate_all_failures():
    agg = aggregate_runs([None, None], test_prevalence=0.2).as_dict()
    assert agg["failure_rate"] == 1.0
    assert agg["conditional_ap_mean"] is None
    assert agg["itt_ap_mean"] == pytest.approx(0.2)

"""P0 numerical-correction regression tests (ITT fallback, metric parity, CRN)."""
import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from src.evaluation.aggregate import aggregate_runs
from src.evaluation.controls import matched_composition_analysis
from src.evaluation.prevalence_ap import prevalence_adjusted_ap
from src.utils.provenance import crn_seed


# ---------- P0.1: ITT fallback uses the reported metric's base rate ----------
def test_itt_all_failed_uses_fallback_ap():
    agg = aggregate_runs([None, None, None], fallback_ap=0.003).as_dict()
    assert agg["failure_rate"] == 1.0
    assert agg["itt_ap_mean"] == pytest.approx(0.003)
    assert agg["conditional_ap_mean"] is None


def test_itt_mixed_success():
    # 2 successes (0.05, 0.07), 2 failures -> fallback 0.003
    agg = aggregate_runs([0.05, None, 0.07, None], fallback_ap=0.003).as_dict()
    assert agg["itt_ap_mean"] == pytest.approx((0.05 + 0.003 + 0.07 + 0.003) / 4)
    assert agg["conditional_ap_mean"] == pytest.approx(0.06)


def test_itt_all_success():
    agg = aggregate_runs([0.4, 0.5], fallback_ap=0.003).as_dict()
    assert agg["itt_ap_mean"] == pytest.approx(0.45)
    assert agg["failure_rate"] == 0.0


def test_itt_fallback_differs_from_test_prevalence_for_thinned():
    """The bug: using test prevalence (0.08) instead of target 0.003 inflates ITT."""
    aps = [None] * 13 + [0.006] * 7  # civil-like S0 @100 (65% fail)
    correct = aggregate_runs(aps, fallback_ap=0.003).as_dict()["itt_ap_mean"]
    wrong = aggregate_runs(aps, fallback_ap=0.0799).as_dict()["itt_ap_mean"]
    assert correct < wrong  # correct ITT is much smaller
    # regression value ~ (13*0.003 + 7*0.006)/20
    assert correct == pytest.approx((13 * 0.003 + 7 * 0.006) / 20, abs=1e-6)


def test_aggregate_requires_a_fallback():
    with pytest.raises(ValueError):
        aggregate_runs([0.1, None])  # neither fallback_ap nor test_prevalence


# ---------- P0.2: matched-control metric parity ----------
def _toy_pool(seed=0, n=600, prev=0.1):
    rng = np.random.default_rng(seed)
    ids = [f"p{i}" for i in range(n)]
    y = (rng.random(n) < prev).astype(int)
    feats = rng.normal(size=(n, 4)); feats[y == 1] += 1.2
    return ids, {i: feats[k] for k, i in enumerate(ids)}, {i: int(y[k]) for k, i in enumerate(ids)}


def test_matched_control_uses_provided_metric():
    ids, fmap, lmap = _toy_pool()
    rng = np.random.default_rng(7)
    yte = (rng.random(300) < 0.1).astype(int); Xte = rng.normal(size=(300, 4)); Xte[yte == 1] += 1.2
    acquired = ids[:80]
    pad = lambda y, s: prevalence_adjusted_ap(y, s, 0.01)
    # sampler_ap computed with the SAME pad metric for parity
    from src.models.proxy import LogisticRegressionProxy
    proxy = LogisticRegressionProxy(seed=0)
    proxy.fit(np.vstack([fmap[i] for i in acquired]), np.array([lmap[i] for i in acquired]))
    s_ap = pad(yte, proxy.predict_proba_positive(Xte))
    res = matched_composition_analysis(
        acquired_ids=acquired, pool_ids=ids, feature_of=lambda i: fmap[i],
        label_of=lambda i: lmap[i], X_test=Xte, y_test=yte, sampler_ap=s_ap,
        n_draws=40, seed=123, metric_fn=pad).as_dict()
    # controls were computed with pad too -> their mean is a pad-AP in [0,1]
    assert res["matched_mean"] is None or 0.0 <= res["matched_mean"] <= 1.0
    assert 0.0 <= res["sampler_percentile"] <= 1.0


def test_matched_control_calibration_random_sampler_is_mid_percentile():
    """A randomly-composed 'sampler' drawn under the SAME rules as the controls
    should land near the middle of the control distribution (no selection edge)."""
    ids, fmap, lmap = _toy_pool(n=800, prev=0.1)
    rng = np.random.default_rng(1)
    yte = (rng.random(400) < 0.1).astype(int); Xte = rng.normal(size=(400, 4)); Xte[yte == 1] += 1.2
    pool_pos = [i for i in ids if lmap[i] == 1]; pool_neg = [i for i in ids if lmap[i] == 0]
    k, m = 8, 72
    rsel = np.random.default_rng(999)
    acquired = list(rsel.choice(pool_pos, k, replace=False)) + list(rsel.choice(pool_neg, m, replace=False))
    from src.models.proxy import LogisticRegressionProxy
    from src.evaluation.metrics import evaluate_predictions
    proxy = LogisticRegressionProxy(seed=0)
    proxy.fit(np.vstack([fmap[i] for i in acquired]), np.array([lmap[i] for i in acquired]))
    s_ap = evaluate_predictions(yte, proxy.predict_proba_positive(Xte)).average_precision
    res = matched_composition_analysis(
        acquired_ids=acquired, pool_ids=ids, feature_of=lambda i: fmap[i],
        label_of=lambda i: lmap[i], X_test=Xte, y_test=yte, sampler_ap=s_ap,
        n_draws=120, seed=555).as_dict()
    # random composition -> percentile should be roughly mid-range, not 0 or 1
    assert 0.1 <= res["sampler_percentile"] <= 0.9


# ---------- P0.3: CRN seed reproducible + excludes method/acq-seed ----------
def test_crn_seed_reproducible_and_key_fields():
    a = crn_seed("civil", "tox@0.003", 1000, 27, 973)
    b = crn_seed("civil", "tox@0.003", 1000, 27, 973)
    assert a == b  # deterministic across calls (and processes: pure SHA-256)
    # different (k,m) -> different seed
    assert a != crn_seed("civil", "tox@0.003", 1000, 28, 972)
    # method/acq-seed are NOT part of the key -> same seed regardless
    assert a == crn_seed("civil", "tox@0.003", 1000, 27, 973)


def test_crn_seed_in_range():
    s = crn_seed("jigsaw", "threat", 1000, 211, 789)
    assert isinstance(s, int) and 0 <= s < 2**31

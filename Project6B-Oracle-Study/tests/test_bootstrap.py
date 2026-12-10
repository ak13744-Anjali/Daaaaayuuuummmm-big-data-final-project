"""Two-level S3-minus-S2 bootstrap (Part 4)."""
import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from src.evaluation.bootstrap import two_level_bootstrap_s3_minus_s2


def _data(seed=0, n=400, prev=0.1):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < prev).astype(int)
    # S2 stronger than S3 on average
    s2 = y * 0.6 + rng.normal(scale=0.3, size=n)
    s3 = {s: y * 0.5 + rng.normal(scale=0.35, size=n) for s in range(10)}
    return y, s2, s3


def test_bootstrap_uses_all_ten_seeds():
    y, s2, s3 = _data()
    out = two_level_bootstrap_s3_minus_s2(y, s2, s3, n_boot=300, seed=0)
    assert out["n_s3_seeds"] == 10
    assert out["s3_seeds"] == list(range(10))


def test_bootstrap_statistic_is_mean_s3_minus_s2():
    y, s2, s3 = _data()
    out = two_level_bootstrap_s3_minus_s2(y, s2, s3, n_boot=200, seed=0)
    exp_s2 = average_precision_score(y, s2)
    exp_s3 = np.mean([average_precision_score(y, s3[s]) for s in range(10)])
    assert out["observed_s2_ap"] == pytest.approx(exp_s2)
    assert out["observed_s3_mean_ap"] == pytest.approx(exp_s3)
    assert out["observed_diff"] == pytest.approx(exp_s3 - exp_s2)


def test_bootstrap_reproducible_given_seed():
    y, s2, s3 = _data()
    a = two_level_bootstrap_s3_minus_s2(y, s2, s3, n_boot=300, seed=7)
    b = two_level_bootstrap_s3_minus_s2(y, s2, s3, n_boot=300, seed=7)
    assert a["ci95_lo"] == b["ci95_lo"] and a["ci95_hi"] == b["ci95_hi"]


def test_bootstrap_paired_shared_resamples_detect_small_diff():
    """When S3 == S2 exactly, the diff distribution must be ~0 and include 0."""
    y, s2, _ = _data()
    s3_equal = {s: s2.copy() for s in range(10)}
    out = two_level_bootstrap_s3_minus_s2(y, s2, s3_equal, n_boot=300, seed=0)
    assert out["observed_diff"] == pytest.approx(0.0, abs=1e-9)
    assert out["ci95_lo"] <= 0.0 <= out["ci95_hi"]
    assert out["excludes_zero"] is False


def test_bootstrap_prevalence_adjusted_fn():
    from src.evaluation.prevalence_ap import prevalence_adjusted_ap
    y, s2, s3 = _data(prev=0.1)
    out = two_level_bootstrap_s3_minus_s2(
        y, s2, s3, ap_fn=lambda yy, ss: prevalence_adjusted_ap(yy, ss, 0.003),
        n_boot=200, seed=0)
    assert np.isfinite(out["observed_diff"])

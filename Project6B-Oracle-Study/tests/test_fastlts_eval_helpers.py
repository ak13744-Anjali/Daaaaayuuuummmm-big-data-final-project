"""Tests for the FAST-LTS eval helpers: paired bootstrap, F1_pi, kind coverage.

The exact pool-based, item-level, overlap-aware rarefaction (which replaced the
old Monte-Carlo `rarefaction_expected_kinds`) is tested in test_diversity.py.
"""
import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from src.evaluation.bootstrap import two_level_bootstrap_paired
from src.evaluation.prevalence_ap import f1_at_prevalence, prevalence_adjusted_ap
from src.experiment.fastlts_eval import effective_number_of_kinds, kind_coverage


def _data(seed=0, n=400, prev=0.1):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < prev).astype(int)
    a = {s: y * 0.5 + rng.normal(scale=0.35, size=n) for s in range(10)}  # method A seeds
    b = {s: y * 0.55 + rng.normal(scale=0.33, size=n) for s in range(10)}  # method B seeds
    return y, a, b


def test_paired_bootstrap_both_stochastic_uses_all_seeds():
    y, a, b = _data()
    out = two_level_bootstrap_paired(y, a, b, n_boot=300, seed=0, name_a="A", name_b="B")
    assert out["n_seeds_a"] == 10 and out["n_seeds_b"] == 10
    exp_a = np.mean([average_precision_score(y, a[s]) for s in range(10)])
    exp_b = np.mean([average_precision_score(y, b[s]) for s in range(10)])
    assert out["observed_diff"] == pytest.approx(exp_a - exp_b, abs=1e-9)


def test_paired_bootstrap_deterministic_vs_stochastic():
    """method B deterministic (one 'seed') still works."""
    y, a, _ = _data()
    bdet = {0: a[0].copy()}
    out = two_level_bootstrap_paired(y, a, bdet, n_boot=200, seed=1, name_a="FAST", name_b="S2")
    assert out["n_seeds_b"] == 1
    assert "ci95_lo" in out and "ci95_hi" in out


def test_paired_bootstrap_identical_methods_include_zero():
    y, a, _ = _data()
    out = two_level_bootstrap_paired(y, a, {s: a[s].copy() for s in a}, n_boot=300, seed=0)
    assert out["observed_diff"] == pytest.approx(0.0, abs=1e-9)
    assert out["ci95_lo"] <= 0.0 <= out["ci95_hi"]
    assert out["excludes_zero"] is False


def test_paired_bootstrap_prevalence_adjusted_metric():
    y, a, b = _data(prev=0.1)
    out = two_level_bootstrap_paired(
        y, a, b, ap_fn=lambda yy, ss: prevalence_adjusted_ap(yy, ss, 0.003),
        n_boot=200, seed=0)
    assert np.isfinite(out["observed_diff"])


def test_f1_at_prevalence_monotone_in_threshold_behaviour():
    # scores perfectly separate -> F1_pi = 1 regardless of pi
    y = np.array([0, 0, 1, 1]); s = np.array([0.1, 0.2, 0.9, 0.8])
    assert f1_at_prevalence(y, s, 0.01) == pytest.approx(1.0)
    assert f1_at_prevalence(y, s, 0.5) == pytest.approx(1.0)


def test_effective_number_of_kinds():
    # all mass in one kind -> effective = 1
    assert effective_number_of_kinds({"a": 10, "b": 0, "c": 0}) == pytest.approx(1.0)
    # uniform over 4 -> effective = 4
    assert effective_number_of_kinds({"a": 5, "b": 5, "c": 5, "d": 5}) == pytest.approx(4.0)
    # none -> 0
    assert effective_number_of_kinds({"a": 0}) == 0.0


def test_kind_coverage_counts_only_positives():
    ids = ["x1", "x2", "x3", "x4"]; labs = [1, 1, 0, 1]
    subtype = {"x1": "a", "x2": "b", "x4": "a"}  # x3 is negative, ignored
    kc = kind_coverage(ids, labs, subtype, ["a", "b", "c", "d"])
    assert kc["per_kind_counts"] == {"a": 2, "b": 1, "c": 0, "d": 0}
    assert kc["n_kinds_covered"] == 2
    assert kc["coverage"] == pytest.approx(0.5)

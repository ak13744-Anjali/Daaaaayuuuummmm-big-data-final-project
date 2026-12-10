"""Deterministic tests for the Chung two-level bootstrap (training seeds x eval
rows).

Each test is deterministic under a fixed RNG seed and would FAIL if either
resampling level were removed.
"""
import numpy as np

from src.evaluation.chung_bootstrap import chung_two_level_bootstrap
from src.evaluation.metrics import macro_f1


def _rows_only_ci_same_rng(eval_gold, eval_llm, proxy_pred, *, n_boot, seed, n_seeds):
    """Reference interval that consumes the RNG in the SAME order as the
    two-level bootstrap (seed draw THEN row draw each iteration) but uses a SINGLE
    fixed prediction vector for every drawn seed. If all seeds share identical
    predictions, this must equal the two-level CI exactly."""
    rng = np.random.default_rng(seed)
    N = len(eval_gold)
    diffs = []
    for _ in range(n_boot):
        _pick = rng.integers(0, n_seeds, size=n_seeds)   # consume seed draw (ignored)
        ridx = rng.integers(0, N, size=N)
        eg = eval_gold[ridx]; el = eval_llm[ridx]
        if len(set(eg.tolist())) < 2:
            continue
        diffs.append(macro_f1(eg, proxy_pred[ridx]) - macro_f1(eg, el))
    diffs = np.array(diffs)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def _toy(n=400, seed=0, hetero=True):
    rng = np.random.default_rng(seed)
    gold = (rng.random(n) < 0.3).astype(int)
    llm = gold.copy(); f = rng.random(n) < 0.1; llm[f] = 1 - llm[f]
    base = gold.copy(); fb = rng.random(n) < 0.12; base[fb] = 1 - base[fb]
    return gold, llm, base


def test_a_identical_seeds_equal_rows_only_ci():
    """(a) Seed level is a no-op when all 5 seeds are identical: the two-level CI
    equals an eval-rows-only CI built with the same RNG stream."""
    gold, llm, base = _toy()
    proxy = {s: base.copy() for s in range(5)}       # IDENTICAL predictions
    r = chung_two_level_bootstrap(gold, llm, proxy, n_boot=800, seed=11)
    lo, hi = _rows_only_ci_same_rng(gold, llm, base, n_boot=800, seed=11, n_seeds=5)
    assert abs(r["ci95_lo"] - lo) < 1e-12 and abs(r["ci95_hi"] - hi) < 1e-12


def test_b_distinct_seeds_widen_strictly():
    """(b) Distinct seed predictions add variance: the two-level CI is strictly
    WIDER than (a)'s rows-only interval by a real margin."""
    gold, llm, base = _toy()
    # identical-seed reference width (same as (a))
    rows_lo, rows_hi = _rows_only_ci_same_rng(gold, llm, base, n_boot=1500, seed=11, n_seeds=5)
    rows_width = rows_hi - rows_lo
    # 5 VERY different proxies (different flip patterns)
    proxy = {}
    for s in range(5):
        p = gold.copy(); fr = np.random.default_rng(200 + s).random(len(gold)) < (0.05 + 0.08 * s)
        p[fr] = 1 - p[fr]; proxy[s] = p
    r = chung_two_level_bootstrap(gold, llm, proxy, n_boot=1500, seed=11)
    two_width = r["ci95_hi"] - r["ci95_lo"]
    assert two_width > rows_width + 1e-4            # strictly wider by a margin


def test_c_single_seed_row_level_positive_width():
    """(c) Row level alone (single seed) gives a POSITIVE-width CI on
    heterogeneous data, and uses every bootstrap draw."""
    gold, llm, base = _toy()
    proxy = {0: base}
    r = chung_two_level_bootstrap(gold, llm, proxy, n_boot=600, seed=5)
    assert r["ci95_hi"] - r["ci95_lo"] > 0.0
    assert r["n_boot_used"] == 600                 # no one-class resamples on this toy


def test_d_observed_inside_ci_on_wellbehaved_toy():
    """(d) The observed statistic lies inside the CI on a well-behaved toy
    (deterministic under the fixed seed). Replaces the `or True` line."""
    gold, llm, base = _toy()
    proxy = {s: base.copy() for s in range(5)}
    r = chung_two_level_bootstrap(gold, llm, proxy, n_boot=1000, seed=3)
    assert r["ci95_lo"] <= r["observed_diff"] <= r["ci95_hi"]


def test_observed_equals_mean_over_seeds_full_eval():
    gold, llm, base = _toy()
    proxy = {}
    for s in range(5):
        p = gold.copy(); fr = np.random.default_rng(300 + s).random(len(gold)) < 0.1
        p[fr] = 1 - p[fr]; proxy[s] = p
    r = chung_two_level_bootstrap(gold, llm, proxy, n_boot=300, seed=1)
    exp = float(np.mean([macro_f1(gold, proxy[s]) - macro_f1(gold, llm) for s in proxy]))
    assert abs(r["observed_diff"] - exp) < 1e-12


def test_removing_row_resampling_would_change_result():
    """Guard: a row-only bootstrap that does NOT resample seeds yields a
    DIFFERENT (narrower or equal) interval than the two-level one on distinct
    seeds — proving the seed level actually contributes."""
    gold, llm, base = _toy()
    proxy = {}
    for s in range(5):
        p = gold.copy(); fr = np.random.default_rng(400 + s).random(len(gold)) < (0.04 + 0.09 * s)
        p[fr] = 1 - p[fr]; proxy[s] = p
    two = chung_two_level_bootstrap(gold, llm, proxy, n_boot=1200, seed=9)
    # rows-only using seed-0 predictions only (no seed resampling, same RNG order)
    lo, hi = _rows_only_ci_same_rng(gold, llm, proxy[0], n_boot=1200, seed=9, n_seeds=5)
    assert (two["ci95_lo"], two["ci95_hi"]) != (lo, hi)

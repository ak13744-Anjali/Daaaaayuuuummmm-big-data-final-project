"""Two-level bootstrap for S3 (seed-averaged) minus S2 (deterministic) AP.

Statistic (Part 4):
  mean_over_S3_seeds( AP_s3_seed ) - AP_s2
evaluated on SHARED stratified test resamples, with the 10 S3 seeds themselves
resampled with replacement. This propagates BOTH test-set uncertainty (paired,
shared across S2 and all S3 seeds) AND acquisition-seed uncertainty.

Procedure:
  1. Build B stratified test resamples (resample positives and negatives
     separately, with replacement) ONCE.
  2. For each resample b:
       ap_s2_b = AP(y_b, s2_scores_b)
       ap_s3_seed_b = AP(y_b, s3_scores[seed]_b) for each seed
       resample the seeds with replacement -> mean ap_s3_b
       diff_b = mean_ap_s3_b - ap_s2_b
  3. Report observed diff (full-sample) + 95% percentile interval over diff_b.

`ap_fn(y, scores)` selects ordinary AP or prevalence-adjusted AP (for thinned
settings). k=0 / single-class S3 seeds are handled by the caller's ITT policy
BEFORE calling this (pass their ITT scores or exclude per policy); here we
require >=2 classes in each resample and skip degenerate resamples.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.metrics import average_precision_score


def _stratified_resample_indices(y, n_boot, seed):
    y = np.asarray(y).astype(int)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        bp = rng.choice(pos, size=len(pos), replace=True)
        bn = rng.choice(neg, size=len(neg), replace=True)
        out.append(np.concatenate([bp, bn]))
    return out


def two_level_bootstrap_s3_minus_s2(
    y_test,
    s2_scores,
    s3_scores_by_seed: dict,
    *,
    ap_fn: Callable | None = None,
    n_boot: int = 2000,
    seed: int = 0,
):
    """Return a dict with the observed diff, 95% CI, and reproducibility info.

    s3_scores_by_seed: {seed -> score vector aligned to y_test}. Must contain
    the FULL set of acquisition seeds used for the point estimate (checked by
    the caller/tests).
    """
    y = np.asarray(y_test).astype(int)
    if ap_fn is None:
        ap_fn = lambda yy, ss: average_precision_score(yy, ss)
    seeds = sorted(s3_scores_by_seed.keys())
    s3_mat = np.vstack([np.asarray(s3_scores_by_seed[s], dtype=float) for s in seeds])
    s2 = np.asarray(s2_scores, dtype=float)

    # observed full-sample statistic
    obs_s2 = ap_fn(y, s2)
    obs_s3_mean = float(np.mean([ap_fn(y, s3_mat[i]) for i in range(len(seeds))]))
    observed_diff = obs_s3_mean - obs_s2

    resamples = _stratified_resample_indices(y, n_boot, seed)
    rng = np.random.default_rng(seed + 1)
    diffs = []
    for idx in resamples:
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        ap_s2_b = ap_fn(yb, s2[idx])
        # resample the acquisition seeds with replacement
        seed_pick = rng.integers(0, len(seeds), size=len(seeds))
        ap_s3_b = np.mean([ap_fn(yb, s3_mat[j][idx]) for j in seed_pick])
        diffs.append(ap_s3_b - ap_s2_b)
    diffs = np.array(diffs)
    return {
        "statistic": "mean_S3seed_AP - deterministic_S2_AP (paired shared test resamples)",
        "observed_diff": float(observed_diff),
        "observed_s2_ap": float(obs_s2),
        "observed_s3_mean_ap": float(obs_s3_mean),
        "ci95_lo": float(np.percentile(diffs, 2.5)),
        "ci95_hi": float(np.percentile(diffs, 97.5)),
        "n_boot": int(n_boot),
        "n_boot_used": int(len(diffs)),
        "n_s3_seeds": len(seeds),
        "s3_seeds": seeds,
        "bootstrap_seed": seed,
        "excludes_zero": bool(np.percentile(diffs, 2.5) > 0 or np.percentile(diffs, 97.5) < 0),
    }


def two_level_bootstrap_paired(
    y_test,
    scores_a_by_seed: dict,
    scores_b_by_seed: dict,
    *,
    ap_fn: Callable | None = None,
    n_boot: int = 2000,
    seed: int = 0,
    name_a: str = "A",
    name_b: str = "B",
):
    """General paired two-level bootstrap of (mean_seed A − mean_seed B).

    Handles both methods stochastic (resample BOTH seed sets with replacement)
    OR either deterministic (a seed set of size 1 is simply reused every draw).
    Shared paired test resamples are applied to ALL score vectors of both
    methods, so the comparison uses consistent test records. `ap_fn(y,s)` is the
    metric (ordinary AP, prevalence-adjusted AP, or F1_pi).
    """
    y = np.asarray(y_test).astype(int)
    if ap_fn is None:
        ap_fn = lambda yy, ss: average_precision_score(yy, ss)
    seeds_a = sorted(scores_a_by_seed.keys())
    seeds_b = sorted(scores_b_by_seed.keys())
    A = np.vstack([np.asarray(scores_a_by_seed[s], dtype=float) for s in seeds_a])
    B = np.vstack([np.asarray(scores_b_by_seed[s], dtype=float) for s in seeds_b])

    obs_a = float(np.mean([ap_fn(y, A[i]) for i in range(len(seeds_a))]))
    obs_b = float(np.mean([ap_fn(y, B[i]) for i in range(len(seeds_b))]))
    observed_diff = obs_a - obs_b

    resamples = _stratified_resample_indices(y, n_boot, seed)
    rng = np.random.default_rng(seed + 1)
    diffs = []
    for idx in resamples:
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        pick_a = rng.integers(0, len(seeds_a), size=len(seeds_a))
        pick_b = rng.integers(0, len(seeds_b), size=len(seeds_b))
        a_mean = np.mean([ap_fn(yb, A[j][idx]) for j in pick_a])
        b_mean = np.mean([ap_fn(yb, B[j][idx]) for j in pick_b])
        diffs.append(a_mean - b_mean)
    diffs = np.array(diffs)
    lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    return {
        "statistic": f"mean_seed({name_a}) - mean_seed({name_b}); paired shared test resamples",
        "name_a": name_a, "name_b": name_b,
        "observed_a": obs_a, "observed_b": obs_b, "observed_diff": float(observed_diff),
        "ci95_lo": lo, "ci95_hi": hi,
        "n_boot": int(n_boot), "n_boot_used": int(len(diffs)),
        "n_seeds_a": len(seeds_a), "n_seeds_b": len(seeds_b),
        "bootstrap_seed": seed,
        "excludes_zero": bool(lo > 0 or hi < 0),
    }

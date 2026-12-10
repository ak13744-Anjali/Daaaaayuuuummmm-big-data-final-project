"""Aggregation across seeds with explicit failure accounting (C3/C4).

Reports, for a set of same-config runs (varying seed):
  - failure_rate: fraction of runs with single_class_failure (or no AP).
  - conditional_ap: mean/std AP among SUCCESSFUL runs only.
  - itt_ap: intention-to-treat AP under a stated fallback policy, where failed
            runs are assigned the fallback AP (NOT inserted into raw model
            metrics — kept as a separate, clearly-labeled field).

Fallback policy (documented): on failure the system falls back to a random
ranking of the table. The EXPECTED AP of a random ranking under the REPORTED
metric is the metric's base rate:
  - ordinary AP  -> test positive prevalence,
  - prevalence-adjusted AP at target pi -> pi (NOT the test prevalence).
The caller MUST pass the correct `fallback_ap` for the reported metric
(P0.1 fix). This theoretical reference is distinguished from any realized
finite-sample AP and is never inserted into raw model-metric fields.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (95% default).

    Used for failure-rate CIs. Robust at extreme proportions (0% / 100%) and
    small n, unlike the normal approximation.
    """
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


@dataclass
class SeedAggregate:
    n_runs: int
    n_success: int
    failure_rate: float
    conditional_ap_mean: float | None
    conditional_ap_std: float | None
    itt_ap_mean: float | None
    itt_fallback_ap: float
    fallback_policy: str
    failure_rate_wilson_lo: float = float("nan")
    failure_rate_wilson_hi: float = float("nan")

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def aggregate_runs(
    aps: list[float | None],
    *,
    fallback_ap: float | None = None,
    test_prevalence: float | None = None,
) -> SeedAggregate:
    """Aggregate a list of per-seed APs (None == failure).

    `fallback_ap` (P0.1): the random-ranking reference under the REPORTED metric
    — test prevalence for ordinary AP, or target pi for prevalence-adjusted AP.
    `test_prevalence` is accepted for backward compatibility and used only if
    `fallback_ap` is not given (callers should pass `fallback_ap`).
    """
    if fallback_ap is None:
        if test_prevalence is None:
            raise ValueError("pass fallback_ap (preferred) or test_prevalence")
        fallback_ap = test_prevalence
    fallback = float(fallback_ap)

    n = len(aps)
    successes = [a for a in aps if a is not None and not np.isnan(a)]
    n_succ = len(successes)
    fail_rate = (n - n_succ) / n if n else 0.0

    cond_mean = float(np.mean(successes)) if successes else None
    cond_std = float(np.std(successes)) if successes else None

    itt_vals = [a if (a is not None and not np.isnan(a)) else fallback for a in aps]
    itt_mean = float(np.mean(itt_vals)) if itt_vals else None

    n_fail = n - n_succ
    wlo, whi = wilson_interval(n_fail, n)
    return SeedAggregate(
        n_runs=n,
        n_success=n_succ,
        failure_rate=fail_rate,
        conditional_ap_mean=cond_mean,
        conditional_ap_std=cond_std,
        itt_ap_mean=itt_mean,
        itt_fallback_ap=fallback,
        fallback_policy=(
            "on single_class_failure, fall back to random table ranking; "
            "ITT uses E[AP]=fallback_ap (base rate of the REPORTED metric: "
            "test prevalence for AP, target pi for prevalence-adjusted AP)"
        ),
        failure_rate_wilson_lo=wlo,
        failure_rate_wilson_hi=whi,
    )

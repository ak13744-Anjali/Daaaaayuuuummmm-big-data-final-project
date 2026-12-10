"""Positive-kind diversity for rare-positive discovery (Direction B outcome 2).

Sampling unit = a POSITIVE ITEM (a 20NG document, a CUAD passage), NOT a
"kind token". An item may carry MULTIPLE kinds (CUAD: a passage can be both
Non-Compete and Exclusivity); 20NG items carry exactly one. All measures below
count items, so overlapping labels are handled correctly.

Measures:
  - normalised_kind_coverage: (# distinct kinds the run's acquired positives
    cover) / (# kinds in the frozen kind set).
  - effective_number_of_kinds: exp(Shannon entropy) of the per-kind item counts
    (a Hill q=1 number; how many kinds "effectively" appear, evenness-aware).
  - expected_kinds_covered_pool: the EXACT expected number of distinct kinds a
    uniform random draw of `m` positive items from the pool's positives would
    cover, using the hypergeometric miss probability per kind
        P(kind j missed) = C(N - n_j, m) / C(N, m),
    where N = # positive items in the pool, n_j = # pool positive items carrying
    kind j, m = # positive items the run found. Expected coverage =
        sum_j (1 - P(kind j missed)).
    This is item-level and overlap-aware (an item carrying 2 kinds counts once
    toward m but toward n_j for both kinds).
  - coverage_minus_expected: observed distinct kinds covered MINUS the pool
    expectation at the run's own m. Positive => the sampler covers more kinds
    than a random draw of the same yield; ~0 => no diversity gain beyond yield;
    negative => worse than random for its yield.

The pool expectation is computed in LOG space (lgamma) so it is exact and stable
for large N (CUAD/20NG pools have thousands of positives).
"""
from __future__ import annotations

from math import lgamma, exp
from collections import defaultdict
from typing import Iterable, Mapping

import numpy as np


# ------------------------------------------------------------------ counting --
def positive_kind_counts(
    acquired_ids: Iterable[str],
    acquired_labels: Iterable[int],
    kinds_of_id: Mapping[str, Iterable[str]],
    all_kinds: list[str],
):
    """Per-kind count of ACQUIRED POSITIVE ITEMS, multi-label aware.

    An acquired positive item carrying kinds {A, B} increments BOTH A and B, but
    is a single item (so it counts once toward the run's positive yield m).
    Returns (per_kind_counts, n_positive_items).
    """
    counts = {k: 0 for k in all_kinds}
    kset = set(all_kinds)
    n_pos_items = 0
    for i, y in zip(acquired_ids, acquired_labels):
        if int(y) != 1:
            continue
        ks = kinds_of_id.get(i)
        if ks is None:
            continue
        # normalise a single-label string or a collection to a set
        if isinstance(ks, str):
            ks = {ks}
        else:
            ks = set(ks)
        if not (ks & kset):
            continue
        n_pos_items += 1
        for k in ks:
            if k in counts:
                counts[k] += 1
    return counts, n_pos_items


def normalised_kind_coverage(per_kind_counts: Mapping[str, int], all_kinds: list[str]) -> float:
    if not all_kinds:
        return 0.0
    covered = sum(1 for k in all_kinds if per_kind_counts.get(k, 0) > 0)
    return covered / len(all_kinds)


def n_kinds_covered(per_kind_counts: Mapping[str, int], all_kinds: list[str]) -> int:
    return sum(1 for k in all_kinds if per_kind_counts.get(k, 0) > 0)


def effective_number_of_kinds(per_kind_counts: Mapping[str, int]) -> float:
    """Hill number q=1 = exp(Shannon entropy) over per-kind item counts."""
    c = np.array([v for v in per_kind_counts.values() if v > 0], dtype=float)
    if c.sum() == 0:
        return 0.0
    p = c / c.sum()
    H = -np.sum(p * np.log(p))
    return float(np.exp(H))


# --------------------------------------------------- exact pool rarefaction --
def _log_comb(n: int, k: int) -> float:
    """log C(n, k), exact via lgamma. Returns -inf for impossible draws."""
    if k < 0 or k > n or n < 0:
        return float("-inf")
    return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)


def prob_kind_missed(N_pool_pos: int, n_j: int, m: int) -> float:
    """P(a uniform draw of m of the N pool positives includes NO item carrying
    kind j) = C(N - n_j, m) / C(N, m). Exact, log-space.
    """
    if m <= 0:
        return 1.0
    if m > N_pool_pos:
        m = N_pool_pos
    if n_j <= 0:
        return 1.0                      # kind absent from pool -> always missed
    if n_j >= N_pool_pos:
        return 0.0                      # every item carries it -> never missed
    num = _log_comb(N_pool_pos - n_j, m)
    den = _log_comb(N_pool_pos, m)
    if num == float("-inf"):
        return 0.0                      # cannot avoid kind j (N - n_j < m)
    return float(exp(num - den))


def expected_kinds_covered_pool(
    pool_kind_counts: Mapping[str, int],
    N_pool_pos: int,
    m: int,
    all_kinds: list[str],
) -> float:
    """Exact expected # of distinct kinds covered by a uniform random draw of
    `m` pool positive items. Sum over kinds of (1 - P(kind missed))."""
    return float(sum(1.0 - prob_kind_missed(N_pool_pos, int(pool_kind_counts.get(k, 0)), m)
                     for k in all_kinds))


def coverage_minus_expected(
    per_kind_counts_observed: Mapping[str, int],
    pool_kind_counts: Mapping[str, int],
    N_pool_pos: int,
    m: int,
    all_kinds: list[str],
) -> dict:
    """Observed distinct kinds covered minus the pool expectation at the run's
    own m. Returns the pieces needed for reporting."""
    obs = n_kinds_covered(per_kind_counts_observed, all_kinds)
    exp_k = expected_kinds_covered_pool(pool_kind_counts, N_pool_pos, m, all_kinds)
    K = len(all_kinds)
    return {
        "m_positive_items": int(m),
        "observed_kinds_covered": int(obs),
        "expected_kinds_covered_pool": exp_k,
        "coverage_minus_expected": float(obs - exp_k),
        "normalised_observed": (obs / K) if K else 0.0,
        "normalised_expected": (exp_k / K) if K else 0.0,
        "normalised_coverage_minus_expected": ((obs - exp_k) / K) if K else 0.0,
        "n_kinds_total": K,
    }

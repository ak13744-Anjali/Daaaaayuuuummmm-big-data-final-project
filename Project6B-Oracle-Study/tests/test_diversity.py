"""Hand-verifiable tests for the exact pool-based, item-level, overlap-aware
positive-kind diversity measures."""
import math

import pytest

from src.evaluation.diversity import (
    positive_kind_counts,
    normalised_kind_coverage,
    n_kinds_covered,
    effective_number_of_kinds,
    prob_kind_missed,
    expected_kinds_covered_pool,
    coverage_minus_expected,
)


# ---------------------------------------------------------- miss probability --
def test_prob_kind_missed_hand_value():
    # N=4 pool positives, kind present in n_j=2, draw m=2.
    # P(miss) = C(4-2,2)/C(4,2) = C(2,2)/C(4,2) = 1/6.
    assert prob_kind_missed(4, 2, 2) == pytest.approx(1 / 6)


def test_prob_kind_missed_edges():
    assert prob_kind_missed(10, 0, 3) == 1.0        # kind absent from pool
    assert prob_kind_missed(10, 10, 3) == 0.0       # every item carries it
    assert prob_kind_missed(10, 5, 0) == 1.0        # drew nothing
    # m > N clamps to N; drawing all positives always covers a present kind.
    assert prob_kind_missed(5, 2, 9) == pytest.approx(0.0)
    # cannot avoid kind j when N - n_j < m  -> miss prob 0
    assert prob_kind_missed(5, 4, 3) == pytest.approx(0.0)


def test_prob_kind_missed_single_draw_is_complement_of_fraction():
    # m=1: P(miss) = (N - n_j)/N
    assert prob_kind_missed(7, 3, 1) == pytest.approx(4 / 7)


# ---------------------------------------- single-label counting + expectation --
def test_single_label_counts_and_coverage():
    all_kinds = ["A", "B", "C"]
    kinds_of_id = {"d1": "A", "d2": "A", "d3": "B", "neg": "A"}
    ids = ["d1", "d2", "d3", "neg"]
    labs = [1, 1, 1, 0]        # 'neg' is label 0 -> ignored
    counts, m = positive_kind_counts(ids, labs, kinds_of_id, all_kinds)
    assert counts == {"A": 2, "B": 1, "C": 0}
    assert m == 3              # three positive ITEMS
    assert n_kinds_covered(counts, all_kinds) == 2
    assert normalised_kind_coverage(counts, all_kinds) == pytest.approx(2 / 3)


def test_single_label_pool_expectation_hand_value():
    # Pool: 4 positives, kind A in 2 of them; draw m=2.
    # Expected coverage of A = 1 - 1/6 = 5/6.
    all_kinds = ["A"]
    assert expected_kinds_covered_pool({"A": 2}, 4, 2, all_kinds) == pytest.approx(5 / 6)


# ------------------------------------------------- overlapping (multi) labels --
def test_overlapping_label_counts_single_item_counts_once_toward_m():
    all_kinds = ["A", "B", "C"]
    # item1 carries BOTH A and B; item2 A; item3 C
    kinds_of_id = {"p1": ["A", "B"], "p2": ["A"], "p3": ["C"]}
    ids = ["p1", "p2", "p3"]
    labs = [1, 1, 1]
    counts, m = positive_kind_counts(ids, labs, kinds_of_id, all_kinds)
    assert counts == {"A": 2, "B": 1, "C": 1}
    assert m == 3              # THREE items, even though 4 kind-tokens
    assert n_kinds_covered(counts, all_kinds) == 3


def test_overlapping_label_pool_expectation_hand_value():
    # Pool positives: item1={A,B}, item2={A}, item3={C} -> N=3,
    # n_A=2, n_B=1, n_C=1. Draw m=1:
    #   P(miss A)=C(1,1)/C(3,1)=1/3 ; P(miss B)=P(miss C)=C(2,1)/C(3,1)=2/3
    #   E[kinds] = (1-1/3)+(1-2/3)+(1-2/3) = 2/3 + 1/3 + 1/3 = 4/3
    all_kinds = ["A", "B", "C"]
    pool = {"A": 2, "B": 1, "C": 1}
    assert expected_kinds_covered_pool(pool, 3, 1, all_kinds) == pytest.approx(4 / 3)


def test_coverage_minus_expected_report_shape_and_sign():
    all_kinds = ["A", "B", "C"]
    pool = {"A": 10, "B": 10, "C": 10}        # balanced pool, N=15 positives
    # A sampler that found m=3 positives covering all 3 kinds -> above a random
    # draw (which would usually miss at least one kind at m=3).
    observed = {"A": 1, "B": 1, "C": 1}
    r = coverage_minus_expected(observed, pool, N_pool_pos=15, m=3, all_kinds=all_kinds)
    assert r["observed_kinds_covered"] == 3
    assert r["m_positive_items"] == 3
    assert 0.0 < r["expected_kinds_covered_pool"] < 3.0
    assert r["coverage_minus_expected"] > 0.0
    assert r["n_kinds_total"] == 3
    assert r["normalised_coverage_minus_expected"] == pytest.approx(
        r["coverage_minus_expected"] / 3)


def test_effective_number_of_kinds_uniform_and_skewed():
    # perfectly even over 3 kinds -> effective number = 3
    assert effective_number_of_kinds({"A": 5, "B": 5, "C": 5}) == pytest.approx(3.0)
    # all mass on one kind -> effective number = 1
    assert effective_number_of_kinds({"A": 9, "B": 0, "C": 0}) == pytest.approx(1.0)


def test_large_pool_no_overflow():
    # thousands of pool positives must not overflow (log-space).
    val = expected_kinds_covered_pool({"A": 300, "B": 50, "C": 5}, 4000, 200,
                                      ["A", "B", "C"])
    assert 0.0 <= val <= 3.0
    # kind A (300/4000, m=200) is almost surely hit; C (5/4000) often missed.
    assert val > 1.0

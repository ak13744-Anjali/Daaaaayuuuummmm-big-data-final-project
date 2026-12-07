"""Fault injection: each test breaks one thing on purpose and asserts the harness catches it.
    python -m tests.test_harness   (or pytest tests/test_harness.py)"""
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p6.checks import LoopGuard, check_embeddings, check_splits, check_teacher_pilot   # noqa: E402
from p6.config import ExperimentConfig                                             # noqa: E402
from p6.harness import CheckFailed, Harness                                        # noqa: E402
from p6.loop import run_arm                                                        # noqa: E402
from p6.samplers import RandomArm                                                  # noqa: E402
from p6.splits import make_splits                                                  # noqa: E402
from p6.teacher import LabelCache, SimulatedTeacher                                # noqa: E402
from tests.synthetic import make_synthetic                                         # noqa: E402

CFG = ExperimentConfig(seeds=(0,), budgets=(250, 500), n_clusters=10)


def _h():
    return Harness(tempfile.mkdtemp(prefix="p6t_"), verbose=False)


def expect_fail(fn, label):
    try:
        fn()
    except CheckFailed as e:
        print(f"ok   caught: {label}  ({str(e)[:90]})")
        return
    raise AssertionError(f"NOT caught: {label}")


def test_unnormalised_embeddings():
    b = make_synthetic(n=5000)
    X = b.X * 1.3
    df = pd.DataFrame({"id": b.ids, "text": b.text})
    h = _h()
    def run():
        with h.step("C1"):
            check_embeddings(h, "x", df, X, "id", text_col="text")
    expect_fail(run, "embeddings not L2-normalised")


def test_misaligned_rows():
    b = make_synthetic(n=5000)
    df = pd.DataFrame({"id": b.ids[:-1], "text": b.text[:-1]})
    h = _h()
    def run():
        with h.step("C1"):
            check_embeddings(h, "x", df, b.X[:-1][::-1], "id", text_col="text",
                             encoder=lambda texts: b.X[[int(i) for i in pd.Index(b.text).get_indexer(texts)]])
    expect_fail(run, "parquet/npy row order mismatch (re-encode spot check)")


def test_group_leakage():
    b = make_synthetic(n=20_000, grouped=True)
    sp = make_splits(b.gold, b.groups, CFG, grouped=True)
    g_test = b.groups[sp.test[0]]
    moved = np.flatnonzero(b.groups == g_test)[:1]          # move one row of a test contract into the pool
    sp.test = np.setdiff1d(sp.test, moved)
    sp.test_llm = np.intersect1d(sp.test_llm, sp.test)
    sp.pool = np.sort(np.concatenate([sp.pool, moved]))
    h = _h()
    def run():
        with h.step("C3"):
            check_splits(h, b, sp, CFG, grouped=True)
    expect_fail(run, "a contract split across test and pool")


def test_split_drift_after_freeze():
    b = make_synthetic(n=20_000)
    d = tempfile.mkdtemp(prefix="p6t_")
    h = Harness(d, verbose=False)
    with h.step("C3"):
        check_splits(h, b, make_splits(b.gold, b.groups, CFG, grouped=False), CFG, grouped=False)
    h2 = Harness(d, verbose=False)
    cfg2 = replace(CFG, split_seed=99)
    def run():
        with h2.step("C3"):
            check_splits(h2, b, make_splits(b.gold, b.groups, cfg2, grouped=False), cfg2, grouped=False)
    expect_fail(run, "splits changed after being frozen")


def test_noisy_teacher_at_needle_prevalence():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(100, int), np.zeros(400, int)]
    yt = y.copy()
    yt[100:][rng.random(400) < 0.03] = 1                    # 3% FPR, looks fine on a balanced pilot...
    b = make_synthetic(n=100)
    t = SimulatedTeacher("p", "x", LabelCache(":memory:"), gold_by_id={}, fnr=0, fpr=0)
    h = _h()
    def run():
        with h.step("C5"):
            check_teacher_pilot(h, t, y, yt, prevalence=0.003)   # ...but precision at 0.3% prevalence is ~0.09
    expect_fail(run, "teacher FPR too high for a 0.3% needle")


def test_sampler_selects_labelled_row():
    b = make_synthetic(n=20_000)
    sp = make_splits(b.gold, b.groups, CFG, grouped=False)
    t = SimulatedTeacher(b.name, "x", LabelCache(":memory:"), gold_by_id=dict(zip(b.ids, b.gold.tolist())),
                         fnr=0, fpr=0)

    class Cheater(RandomArm):
        name = "cheater"
        def select(self, ctx, b_, rng):
            return np.flatnonzero(ctx.labels >= 0)[:b_], {}

    h = _h()
    def run():
        with h.step("C6"):
            g = LoopGuard(h, sp.pool, np.concatenate([sp.test, sp.dev]))
            run_arm(Cheater(), b.X[sp.pool], b.ids[sp.pool], None, t, CFG, 0, g)
    expect_fail(run, "sampler re-selects already-labelled rows")


def test_sampler_selects_test_row():
    b = make_synthetic(n=20_000)
    sp = make_splits(b.gold, b.groups, CFG, grouped=False)
    t = SimulatedTeacher(b.name, "x", LabelCache(":memory:"), gold_by_id=dict(zip(b.ids, b.gold.tolist())),
                         fnr=0, fpr=0)
    # bug simulation: loop is handed the full dataset instead of the pool
    h = _h()
    def run():
        with h.step("C6"):
            g = LoopGuard(h, np.arange(len(b)), np.concatenate([sp.test, sp.dev]))
            run_arm(RandomArm(), b.X, b.ids, None, t, CFG, 0, g)
    expect_fail(run, "loop handed test rows (wrong array passed)")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("all fault-injection tests passed")

"""Step 6: the shared active-labelling loop. One call = one (predicate, arm, seed) trajectory up to max(budgets);
snapshots of the student are stored at every budget in cfg.budgets (nested budgets: B=500 is the prefix of B=2000)."""
from __future__ import annotations

import time
import zlib
from dataclasses import dataclass, field

import numpy as np

from .samplers import PoolView
from .student import fit_student, snapshot


def seed_batch_positions(n_pool: int, b0: int, seed: int) -> np.ndarray:
    """Identical for every arm at a given seed -> paired comparison across arms."""
    return np.sort(np.random.default_rng([seed, 7_777]).choice(n_pool, b0, replace=False))


@dataclass
class RunResult:
    arm: str
    seed: int
    order: np.ndarray                 # pool positions in labelling order
    labels: np.ndarray                # teacher labels in the same order
    rounds: list = field(default_factory=list)
    snapshots: dict = field(default_factory=dict)   # budget -> student snapshot
    bandit: dict | None = None
    requests: int = 0                 # label requests made by this arm (budget axis)


def run_arm(sampler, X_pool, pool_ids, pool_text, teacher, cfg, seed, guard=None) -> RunResult:
    """pool_text: what the teacher reads for each pool row (None for SimulatedTeacher)."""
    rng = np.random.default_rng([seed, zlib.crc32(sampler.name.encode())])
    ctx = PoolView(X_pool, pool_ids)
    B_max = max(cfg.budgets)
    order, labs = [], []
    res = RunResult(sampler.name, seed, None, None)

    def label(pos):
        t0 = time.perf_counter()
        y = teacher.label(pool_ids[pos], None if pool_text is None else [pool_text[i] for i in pos])
        res.requests += len(pos)
        y = np.where(y < 0, 0, y).astype(np.int8)     # unparseable -> negative; rate is checked in C5/C7
        ctx.labels[pos] = y
        order.extend(pos.tolist())
        labs.extend(y.tolist())
        return y, time.perf_counter() - t0

    def refit():
        t0 = time.perf_counter()
        lab = ctx.labels >= 0
        ctx.model = fit_student(ctx.X[lab], ctx.labels[lab], cfg.lr_C)
        return time.perf_counter() - t0

    # ---- round 0: shared random seed batch
    sb = seed_batch_positions(len(X_pool), cfg.seed_batch, seed)
    if guard:
        guard.seed_batch(sampler.name, seed, pool_ids[sb], sb)
    y, t_lab = label(sb)
    t_fit = refit()
    sampler.reset(ctx, rng)
    res.rounds.append({"round": 0, "n": len(order), "pos_found": int(np.sum(labs)), "select_s": 0.0,
                       "label_s": t_lab, "fit_s": t_fit, "degenerate": bool(getattr(ctx.model, "degenerate", False))})
    if len(order) in cfg.budgets:
        res.snapshots[len(order)] = snapshot(ctx.model)

    # ---- adaptive rounds
    while len(order) < B_max:
        ctx.round += 1
        b = min(cfg.batch, B_max - len(order))
        t0 = time.perf_counter()
        pos, info = sampler.select(ctx, b, rng)
        t_sel = time.perf_counter() - t0
        pos = np.asarray(pos, dtype=np.int64)
        if guard:
            guard.round(sampler.name, seed, ctx, pos, b, len(order), B_max)
        y, t_lab = label(pos)
        t_fit = refit()
        sampler.observe(ctx, info, y)
        res.rounds.append({"round": ctx.round, "n": len(order), "pos_found": int(np.sum(labs)),
                           "batch_pos": int(y.sum()), "select_s": t_sel, "label_s": t_lab, "fit_s": t_fit,
                           "degenerate": bool(getattr(ctx.model, "degenerate", False)), **info})
        if len(order) in cfg.budgets:
            res.snapshots[len(order)] = snapshot(ctx.model)

    res.order, res.labels = np.array(order), np.array(labs, dtype=np.int8)
    if hasattr(sampler, "pulls"):
        res.bandit = {"pulls": sampler.pulls.tolist(), "wins": sampler.wins.tolist(),
                      "losses": sampler.losses.tolist(), "rewards": list(sampler.rewards)}
    return res


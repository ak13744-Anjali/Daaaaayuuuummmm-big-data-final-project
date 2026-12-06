"""Steps 3-7 for one predicate, every step wrapped in its checkpoint. Step 1-2 (embeddings -> Bundle) are dataset
specific and happen before this (see PIPELINE.md and data.py).

    res = run_predicate(bundle, spec, cfg, teacher, run_dir, usd_per_call=..., usd_cap=...)

Outputs in run_dir: checks.jsonl, manifest.json, splits.npz, clusters.npy, results.parquet, rounds.parquet,
labelled.parquet (row ids + teacher labels per arm/seed, so every curve can be re-derived without new LLM calls).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .checks import (LoopGuard, check_clusters, check_env, check_eval, check_predicate, check_run, check_splits,
                     check_teacher_pilot)
from .cluster import fit_clusters
from .evaluate import evaluate_snapshot, gold_ceiling
from .harness import Harness
from .loop import run_arm
from .samplers import LTSArm, RandomArm, StratifiedALArm
from .splits import enrich_weights, make_splits


def make_arms(cfg, clusters, val):
    return [
        RandomArm(),
        StratifiedALArm(cfg.al_minority_frac),
        LTSArm(clusters, cfg.ts_alpha, cfg.ts_beta, cfg.ts_decay, cfg.ts_max_pos_frac, cfg.ts_reward,
               cfg.ts_val_metric, cfg.ts_baseline, val=val, fill=cfg.ts_fill),
    ]


def run_predicate(bundle, spec, cfg, teacher, run_dir, fixed_test_mask=None, scifact_recall=None,
                  usd_per_call=None, usd_cap=None, n_predicates_in_study=1, stop_after=None, verbose=True):
    run_dir = Path(run_dir)
    h = Harness(run_dir, verbose=verbose)
    y = bundle.gold

    with h.step("C0 env"):
        check_env(h, cfg)

    with h.step("C2 predicate"):
        check_predicate(h, bundle, spec, scifact_recall=scifact_recall)

    with h.step("C3 splits"):
        sp = make_splits(y, bundle.groups, cfg, spec.grouped, fixed_test_mask)
        check_splits(h, bundle, sp, cfg, spec.grouped)
        np.savez(run_dir / "splits.npz", **sp.as_dict())
    if stop_after == "C3":
        return h, sp

    Xp, idp = bundle.X[sp.pool], bundle.ids[sp.pool]
    with h.step("C4 clusters"):
        clusters = fit_clusters(Xp, cfg.n_clusters, cfg.cluster_seed, min_size=cfg.batch)
        check_clusters(h, bundle.name, clusters, y[sp.pool], cfg)
        np.save(run_dir / "clusters.npy", clusters)

    with h.step("C5 teacher pilot"):
        yt = teacher.label(bundle.ids[sp.pilot], list(bundle.text[sp.pilot]))
        rep = sp.pilot[:: max(1, len(sp.pilot) // 20)][:20]
        # determinism: bypass the cache by re-asking under a throwaway predicate key
        key0 = teacher.predicate_key
        teacher.predicate_key = key0 + "#repeat"
        yr = teacher.label(bundle.ids[rep], list(bundle.text[rep]))
        teacher.predicate_key = key0
        agree = float((yr == teacher.label(bundle.ids[rep], list(bundle.text[rep]))).mean())
        arms_n = 3
        projected = (arms_n * len(cfg.seeds) * max(cfg.budgets) + len(sp.test_llm) + len(sp.pilot)) * n_predicates_in_study
        check_teacher_pilot(h, teacher, y[sp.pilot], yt, sp.prevalence, repeat_agree=agree,
                            usd_per_call=usd_per_call, projected_calls=projected, usd_cap=usd_cap,
                            soft=None if bundle.soft is None else bundle.soft[sp.pilot])
    if stop_after == "C5":
        return h, sp

    # teacher labels on test_llm (once), dev val for LTS reward
    t_tl = np.where((t := teacher.label(bundle.ids[sp.test_llm], list(bundle.text[sp.test_llm]))) < 0, 0, t)
    w_tl = enrich_weights(y[sp.test_llm], sp.prevalence)
    val = (bundle.X[sp.dev], y[sp.dev], enrich_weights(y[sp.dev], sp.prevalence))

    rows, rounds, labelled = [], [], []
    forbidden = np.concatenate([sp.test, sp.dev, sp.dropped])
    pool_text = None if teacher.model == "simulated" else bundle.text[sp.pool]
    with h.step("C6 loop"):
        guard = LoopGuard(h, sp.pool, forbidden)
        arm_names = []
        for seed in cfg.seeds:
            for arm in make_arms(cfg, clusters, val):
                res = run_arm(arm, Xp, idp, pool_text, teacher, cfg, seed, guard)
                check_run(h, res, cfg)
                arm_names.append(arm.name)
                for B, snap in res.snapshots.items():
                    m = evaluate_snapshot(snap, bundle.X[sp.test], y[sp.test], bundle.X[sp.test_llm],
                                          y[sp.test_llm], w_tl, t_tl, cfg.gate_t)
                    k = B  # labels used
                    rows.append({"predicate": bundle.name, "arm": arm.name, "seed": seed, "budget": B,
                                 "teacher_pos_found": int(res.labels[:k].sum()),
                                 "gold_pos_found": int(y[sp.pool][res.order[:k]].sum()),
                                 "select_s": float(sum(r["select_s"] for r in res.rounds if r["n"] <= B)),
                                 **m})
                for r in res.rounds:
                    rounds.append({"predicate": bundle.name, "arm": arm.name, "seed": seed,
                                   **{k: v for k, v in r.items() if np.isscalar(v)}})
                labelled.append(pd.DataFrame({"arm": arm.name, "seed": seed, "order": np.arange(len(res.order)),
                                              "row_id": idp[res.order], "teacher": res.labels}))
        h.record("rounds checked by guard", guard.rounds_checked)
        # reproducibility: rerun one trajectory, must be identical
        arm0 = make_arms(cfg, clusters, val)[2]
        again = run_arm(arm0, Xp, idp, pool_text, teacher, cfg, cfg.seeds[0], None)
        first = labelled[2]
        h.check("rerun of lts/seed0 is bit-identical (ids + labels)",
                np.array_equal(idp[again.order], first.row_id.to_numpy()) and np.array_equal(again.labels, first.teacher.to_numpy()))

    df = pd.DataFrame(rows)
    with h.step("C7 eval"):
        ceil = gold_ceiling(Xp, y[sp.pool], bundle.X[sp.test], y[sp.test], cfg.lr_C)
        h.record("gold-trained ceiling (test)", {k: round(v, 4) for k, v in ceil.items()})
        all_lab = sp.pool[pd.Index(idp).get_indexer(pd.concat(labelled).row_id.unique())]
        check_eval(h, df, cfg, ceil, sorted(set(arm_names)), anchor=(spec.role == "anchor"),
                   labelled_global=all_lab, test_global=sp.test,
                   cache_stats=teacher.cache.stats(teacher.predicate_key))
        df["ceiling_f1"] = ceil["f1"]
        df.to_parquet(run_dir / "results.parquet", index=False)
        pd.DataFrame(rounds).to_parquet(run_dir / "rounds.parquet", index=False)
        pd.concat(labelled).to_parquet(run_dir / "labelled.parquet", index=False)
    return h, df

#!/usr/bin/env python3
"""Regenerate the FAST-LTS evaluation from saved histories and the embedding cache.

NO new acquisition. For each dataset, loads the committed acquisition_histories
(S0,S1,S2,S3,FAST_LTS), the cached BGE embeddings, retrains the eval LR on each
prefix, and writes to results/fastlts_eval/<dataset>/:
  - metrics.json : AP/AP_pi + F1_pi for every method/query/seed/budget.
  - bootstrap.json : paired two-level bootstrap FAST-LTS-S2 and FAST-LTS-S3 at
    every budget, on AP/AP_pi and F1_pi.
  - coverage_20ng.json (20ng only): per-method kind coverage + rarefaction +
    effective #kinds at every checkpoint.

Usage: python scripts/run_fastlts_eval.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.data.loaders import load_jigsaw, load_civil_comments, load_20newsgroups  # noqa: E402
from src.embeddings.embedder import BGEEmbedder  # noqa: E402
from src.evaluation.bootstrap import two_level_bootstrap_paired  # noqa: E402
from src.evaluation.prevalence_ap import prevalence_adjusted_ap, f1_at_prevalence  # noqa: E402
from src.evaluation.metrics import evaluate_predictions  # noqa: E402
from src.experiment import step3a as S3A  # noqa: E402
from src.experiment.fastlts_eval import all_method_scores, metric_table  # noqa: E402
from src.evaluation.diversity import (  # noqa: E402
    positive_kind_counts, normalised_kind_coverage, effective_number_of_kinds,
    coverage_minus_expected)
from src.utils.provenance import git_provenance, file_sha256  # noqa: E402

DATASETS = {
    "jigsaw": dict(loader=lambda: load_jigsaw(target="threat", source="hf", conflict_policy="drop_conflicts"),
                   target_prev=None),
    "civil": dict(loader=lambda: load_civil_comments(n_subsample=120000, subsample_seed=0, split_seed=0,
                                                     test_frac=0.35, pool_target_prevalence=0.003, thinning_seed=0),
                  target_prev=0.003),
    "20ng": dict(loader=lambda: load_20newsgroups(split_seed=0, test_frac=0.35, pool_target_prevalence=0.01),
                 target_prev=0.01),
}
BUDGETS = [100, 250, 500, 1000]
PROXY = {"class_weight": "balanced", "C": 1.0, "max_iter": 1000}


def _ap_fn(target_prev):
    if target_prev is not None:
        return lambda y, s: prevalence_adjusted_ap(y, s, target_prev)
    return lambda y, s: evaluate_predictions(y, s).average_precision


def _f1_fn(target_prev):
    if target_prev is not None:
        return lambda y, s: f1_at_prevalence(y, s, target_prev, 0.5)
    return lambda y, s: evaluate_predictions(y, s, threshold=0.5).f1


def main():
    out_root = ROOT / "results/fastlts_eval"; out_root.mkdir(parents=True, exist_ok=True)
    prov = {"git": git_provenance(),
            "note": "regenerated from saved acquisition histories + cached embeddings; NO re-acquisition"}
    (out_root / "provenance.json").write_text(json.dumps(prov, indent=2, default=str))

    only = sys.argv[1] if len(sys.argv) > 1 else None
    items = {only: DATASETS[only]}.items() if only in DATASETS else DATASETS.items()
    for name, spec in items:
        print(f"\n===== {name} =====", flush=True)
        tgt = spec["target_prev"]
        bundle = spec["loader"]()
        emb = BGEEmbedder(batch_size=64, max_length=256, device="cpu")
        feats, _ = S3A.embed_bundle(bundle, emb, ROOT / ".cache_embeddings")
        test_prev = bundle.distribution()["test"]["prevalence"]
        fallback_ap = float(tgt) if tgt is not None else float(test_prev)

        hist = json.loads((ROOT / f"results/step3b_study_{name}/acquisition_histories.json").read_text())
        out_dir = out_root / name; out_dir.mkdir(parents=True, exist_ok=True)

        t = time.perf_counter()
        scores = all_method_scores(hist, feats, BUDGETS, PROXY)
        rows = metric_table(scores, feats, BUDGETS, target_prev=tgt, fallback_ap=fallback_ap)
        (out_dir / "metrics.json").write_text(json.dumps(
            {"dataset": name, "target_prevalence": tgt, "test_prevalence": test_prev,
             "ap_key": "prevalence_adjusted_ap" if tgt is not None else "average_precision",
             "fallback_ap": fallback_ap, "rows": rows}, indent=2, default=str))
        print(f"  metrics: {len(rows)} method/query/seed/budget cells in {time.perf_counter()-t:.0f}s")

        # ---- paired two-level bootstrap: FAST-LTS vs S2 and vs S3, per budget ----
        apf, f1f = _ap_fn(tgt), _f1_fn(tgt)
        queries = sorted(scores["FAST_LTS"].keys())
        boot = {"dataset": name, "statistic_note":
                "mean_seed(FAST_LTS) - mean_seed(S2|S3); paired shared stratified test resamples; "
                "S2 deterministic (1 'seed'); failures excluded from a seed's score set (NA)",
                "by_query_budget": {}}
        for q in queries:
            boot["by_query_budget"][q] = {}
            for b in BUDGETS:
                fast = {s: scores["FAST_LTS"][q][s].get(b) for s in scores["FAST_LTS"][q]}
                fast_total = len(fast)
                fast = {s: v for s, v in fast.items() if v is not None}
                s2 = {s: scores["S2"][q][s].get(b) for s in scores["S2"][q]}
                s2_total = len(s2)
                s2 = {s: v for s, v in s2.items() if v is not None}
                s3 = {s: scores["S3"][q][s].get(b) for s in scores["S3"][q]}
                s3_total = len(s3)
                s3 = {s: v for s, v in s3.items() if v is not None}
                # n_boot: full 2000 at the primary endpoint (1000), 500 at the
                # supporting budgets (keeps all-budget coverage tractable on the
                # large Jigsaw/Civil test sets). Recorded in each result.
                nb = 2000 if b == 1000 else 500
                cell = {}
                # Note: below budget 1000 a seed whose
                # proxy was single-class (NA) is EXCLUDED from the bootstrap
                # rather than given the ITT fallback -> the CI below 1000 is
                # CONDITIONAL on success, not ITT. At budget 1000 there are no
                # failures (seeds_used == seeds_total), so the primary endpoint
                # is unaffected. We report the seed counts so the reader sees it.
                cell["seed_accounting"] = {
                    "budget": b,
                    "fast_seeds_used": len(fast), "fast_seeds_total": fast_total,
                    "s2_seeds_used": len(s2), "s2_seeds_total": s2_total,
                    "s3_seeds_used": len(s3), "s3_seeds_total": s3_total,
                    "conditional_not_itt": bool(len(fast) < fast_total
                                                or len(s2) < s2_total
                                                or len(s3) < s3_total),
                }
                for other_name, other in (("S2", s2), ("S3", s3)):
                    if fast and other:
                        for mkey, mfn in (("AP", apf), ("F1pi", f1f)):
                            r = two_level_bootstrap_paired(
                                feats.y_test, fast, other, ap_fn=mfn, n_boot=nb, seed=0,
                                name_a="FAST_LTS", name_b=other_name)
                            cell[f"FASTLTS_minus_{other_name}_{mkey}"] = r
                    else:
                        cell[f"FASTLTS_minus_{other_name}_note"] = "insufficient trained runs"
                boot["by_query_budget"][q][b] = cell
        (out_dir / "bootstrap.json").write_text(json.dumps(boot, indent=2, default=str))
        # console: budget-1000 AP diffs
        print(f"  bootstrap FAST-LTS @1000 (AP):")
        for q in queries:
            c = boot["by_query_budget"][q][1000]
            for other in ("S2", "S3"):
                r = c.get(f"FASTLTS_minus_{other}_AP")
                if r:
                    print(f"    {q} vs {other}: d={r['observed_diff']:+.4f} "
                          f"CI=[{r['ci95_lo']:+.4f},{r['ci95_hi']:+.4f}] excl0={r['excludes_zero']}")

        # ---- 20NG kind coverage for ALL methods at every checkpoint ----
        # Exact pool-based, item-level, overlap-aware rarefaction. Per-run expected coverage is computed against the POOL's
        # own positive distribution at the RUN's own positive yield m, via
        #   P(kind j missed) = C(N - n_j, m) / C(N, m).
        # No shared "common depth" across methods (the old, uninformative one).
        if name == "20ng":
            subtype = bundle.meta.get("subtype_of_id", {})  # id -> single kind
            kinds = list(bundle.meta.get("positive_subclasses", []))
            # kinds_of_id as sets (multi-label-ready, though 20NG is single-label)
            kinds_of_id = {i: {k} for i, k in subtype.items()}
            # POOL positive distribution (restrict subtype map to the pool ids)
            pool_ids_set = set(bundle.train["id"].astype(str).tolist())
            pool_kind_counts = {k: 0 for k in kinds}
            N_pool_pos = 0
            for i in pool_ids_set:
                ks = kinds_of_id.get(i)
                if ks:
                    N_pool_pos += 1
                    for k in ks:
                        if k in pool_kind_counts:
                            pool_kind_counts[k] += 1
            cov = {"dataset": "20ng", "positive_subclasses": kinds,
                   "n_kinds": len(kinds),
                   "pool_positive_items": N_pool_pos,
                   "pool_kind_counts": pool_kind_counts,
                   "rarefaction": ("exact pool-based item-level overlap-aware: "
                                   "E[kinds]=sum_j(1-C(N-n_j,m)/C(N,m)) at the run's own m"),
                   "by_method": {}, "method_summary": {}}
            by_run = defaultdict(list)
            for method, runs in hist.items():
                for r in runs:
                    by_run[method].append(r)
            for method, runs in by_run.items():
                recs = []
                for r in runs:
                    ids = r["acquired_ids"]; labs = r["acquired_labels"]
                    rb = r.get("budget")
                    for b in BUDGETS:
                        if rb is not None and rb != b:
                            continue
                        pref_ids = ids if rb is not None else ids[:b]
                        pref_labs = labs if rb is not None else labs[:b]
                        pkc, m = positive_kind_counts(pref_ids, pref_labs, kinds_of_id, kinds)
                        rep = coverage_minus_expected(pkc, pool_kind_counts, N_pool_pos, m, kinds)
                        recs.append({"query_id": r.get("query_id"), "seed": r.get("seed"),
                                     "budget": b,
                                     "n_positive_items": m,
                                     "per_kind_counts": pkc,
                                     "normalised_coverage": normalised_kind_coverage(pkc, kinds),
                                     "n_kinds_covered": rep["observed_kinds_covered"],
                                     "effective_n_kinds": effective_number_of_kinds(pkc),
                                     "expected_kinds_covered_pool": rep["expected_kinds_covered_pool"],
                                     "coverage_minus_expected": rep["coverage_minus_expected"],
                                     "normalised_coverage_minus_expected": rep["normalised_coverage_minus_expected"]})
                cov["by_method"][method] = recs
                # primary endpoint: MEAN normalised coverage over the four budgets,
                # per (query,seed) trajectory, then averaged across trajectories.
                by_traj = defaultdict(dict)
                for rec in recs:
                    by_traj[(rec["query_id"], rec["seed"])][rec["budget"]] = rec
                traj_means_cov, traj_means_cme = [], []
                for traj, bb in by_traj.items():
                    covs = [bb[b]["normalised_coverage"] for b in BUDGETS if b in bb]
                    cmes = [bb[b]["coverage_minus_expected"] for b in BUDGETS if b in bb]
                    if covs:
                        traj_means_cov.append(float(np.mean(covs)))
                    if cmes:
                        traj_means_cme.append(float(np.mean(cmes)))
                cov["method_summary"][method] = {
                    "n_trajectories": len(by_traj),
                    "mean_normalised_coverage_over_budgets": (
                        float(np.mean(traj_means_cov)) if traj_means_cov else None),
                    "mean_coverage_minus_expected_over_budgets": (
                        float(np.mean(traj_means_cme)) if traj_means_cme else None),
                }
            (out_dir / "coverage_20ng.json").write_text(json.dumps(cov, indent=2, default=str))
            print(f"  20NG coverage written (exact pool-based rarefaction; "
                  f"N_pool_pos={N_pool_pos}, kinds={len(kinds)})")
            for method, s in cov["method_summary"].items():
                print(f"    {method:10} mean_norm_cov={s['mean_normalised_coverage_over_budgets']} "
                      f"mean_obs-exp={s['mean_coverage_minus_expected_over_budgets']}")

    print(f"\nDONE -> {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

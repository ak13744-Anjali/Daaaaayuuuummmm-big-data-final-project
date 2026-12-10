#!/usr/bin/env python3
"""Phase 1 step 5b: CUAD oracle study under the FROZEN pre-registration
(commit 45945f47; docs/PREREGISTRATION.md §2-§5).

SIMULATED GOLD-LABEL ACQUISITION — NOT LLM labeling. No API calls.

Order (as frozen):
  1. Embed CUAD passages once (cached), build contract-split FrozenFeatures.
  2. Run S2 (3 paraphrases) FIRST -> compute H2 eligibility =
     median over paraphrases of S2 F1_pi @1000 at natural pool prevalence >= 0.25.
  3. Run S0 x20, S1 x3, S3 x10x3, FAST-LTS x10x3.
  4. Evaluate: AP, F1_pi, discovery, failure accounting, exact pool-based
     diversity (all methods, all checkpoints), paired two-level bootstraps for
     H1 (vs S0), H2 (vs S2), H3 (vs S3) with AP and F1_pi CIs side by side.
  5. Apply the frozen H2 per-paraphrase joint rule and emit a verdict.

CUAD deployment prevalence = natural pool prevalence, so F1_pi == natural F1
(target_prev=None), matching the eligibility definition.

Usage: python scripts/run_cuad_study.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.data.cuad import load_cuad, CUAD_KINDS  # noqa: E402
from src.embeddings.embedder import BGEEmbedder  # noqa: E402
from src.evaluation.aggregate import aggregate_runs  # noqa: E402
from src.evaluation.bootstrap import two_level_bootstrap_paired  # noqa: E402
from src.evaluation.metrics import evaluate_predictions  # noqa: E402
from src.evaluation.prevalence_ap import f1_at_prevalence  # noqa: E402
from src.evaluation.diversity import (  # noqa: E402
    positive_kind_counts, normalised_kind_coverage, effective_number_of_kinds,
    coverage_minus_expected)
from src.experiment import step3a as S3A  # noqa: E402
from src.experiment.step3b import run_feedback_trajectory, run_simple_trajectory  # noqa: E402
from src.sampling.feedback_samplers import S2GreedyFeedback, S3ExploreBalanced  # noqa: E402
from src.sampling.query_sampler import QueryTopKSampler  # noqa: E402
from src.sampling.random_sampler import RandomSampler  # noqa: E402
from src.sampling.fast_lts import FastLTS  # noqa: E402
from src.embeddings.clustering import kmeans_labels  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.provenance import file_sha256, git_provenance  # noqa: E402
from src.utils.seeds import set_global_seed  # noqa: E402

PREREG_COMMIT = "45945f477709506f6986d317e387a89ebe588c3d"
BUDGETS = [100, 250, 500, 1000]
S0_SEEDS = list(range(20))
STOCH_SEEDS = list(range(10))
PROXY = {"class_weight": "balanced", "C": 1.0, "max_iter": 1000}
ELIGIBILITY_FLOOR = 0.25
NI_MARGIN = 0.05  # F1_pi lower bound of (FAST-LTS - S2) must be > -0.05
LOCAL_JSON = ROOT / "data/raw/cuad/CUAD_v1/CUAD_v1.json"


def _cp(run, b):
    return next((c for c in run["checkpoints"] if c["budget"] == b), None)


def main():
    # cuad_v2: exact kind mapping and F1_pi at pool prevalence (supersedes results/cuad).
    out_dir = ROOT / "results/cuad_v2"; out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    bundle, kinds_of_id = load_cuad(
        local_json=str(LOCAL_JSON) if LOCAL_JSON.exists() else None,
        split_seed=0, test_frac=0.35)
    dist = bundle.distribution()
    print(f"CUAD: pool N={dist['train']['n']} (prev {dist['train']['prevalence']:.4f}) "
          f"test N={dist['test']['n']} (prev {dist['test']['prevalence']:.4f})", flush=True)

    qcfg = load_config(ROOT / "configs/queries_cuad_restrictive.yaml")
    paraphrases = qcfg["paraphrases"]
    instr = qcfg.get("bge_query_instruction", "")
    kinds = list(CUAD_KINDS)

    emb = BGEEmbedder(batch_size=64, max_length=256, device="cpu")
    feats, etime = S3A.embed_bundle(bundle, emb, ROOT / ".cache_embeddings")
    print(f"embeddings: {etime}", flush=True)
    qvecs = {p["id"]: emb.embed([instr + p["text"]])[0] for p in paraphrases}

    # CUAD runs at NATURAL prevalence. The frozen protocol (PREREGISTRATION §5)
    # evaluates deployment F1 (F1_pi) at the natural POOL prevalence, NOT the
    # test prevalence. We keep AP as ITT (target_prevalence=None for the stored
    # test_scores path) and compute F1_pi analytically at pool_prev below.
    tgt = None
    test_prev = dist["test"]["prevalence"]
    pool_prev = dist["train"]["prevalence"]      # frozen deployment prevalence
    fallback = float(test_prev)                   # AP ITT fallback (unchanged)
    print(f"  pool_prev(deployment)={pool_prev:.5f}  test_prev={test_prev:.5f} "
          f"-> F1_pi computed at POOL prevalence", flush=True)

    # pool kind distribution (item-level, multi-label) for exact rarefaction
    pool_ids_set = set(bundle.train["id"].tolist())
    pool_kind_counts = {k: 0 for k in kinds}
    N_pool_pos = 0
    for rid in pool_ids_set:
        ks = set(kinds_of_id.get(rid, []))
        if ks:
            N_pool_pos += 1
            for k in ks:
                pool_kind_counts[k] += 1

    cluster_lbl = kmeans_labels(
        feats.pool_ids, feats.X_pool, n_clusters=50,
        cache_dir=ROOT / ".cache_embeddings",
        dataset_key=f"cuad_{bundle.meta['split_fingerprint']}",
        embed_meta=feats.embed_meta)

    results = {"S0": [], "S1": [], "S2": [], "S3": [], "FAST_LTS": []}

    # -------- S2 FIRST (eligibility) --------
    print("\n[1/5] S2 (eligibility first) ...", flush=True)
    for p in paraphrases:
        qv = qvecs[p["id"]]; set_global_seed(0)
        results["S2"].append(run_feedback_trajectory(
            bundle, feats, lambda qv=qv, pid=p["id"]: S2GreedyFeedback(pid, qv, seed=0, proxy_cfg=PROXY),
            max_budget=1000, checkpoints=BUDGETS, proxy_cfg=PROXY, target_prevalence=tgt,
            method="S2_greedy", extra={"query_id": p["id"]}))

    def s2_f1pi_at(b, run):
        """S2 F1_pi at the frozen POOL prevalence (deployment), per PREREG §5."""
        c = _cp(run, b)
        if c is None or c.get("status") != "ok" or c.get("test_scores") is None:
            return None
        return float(f1_at_prevalence(feats.y_test, np.asarray(c["test_scores"]),
                                      pool_prev, threshold=0.5))

    s2_f1_1000 = [s2_f1pi_at(1000, r) for r in results["S2"]]
    s2_f1_1000_valid = [x for x in s2_f1_1000 if x is not None]
    median_s2_f1 = float(np.median(s2_f1_1000_valid)) if s2_f1_1000_valid else None
    eligible = (median_s2_f1 is not None and median_s2_f1 >= ELIGIBILITY_FLOOR)
    print(f"  S2 F1_pi@1000 per paraphrase: "
          f"{[round(x,4) if x is not None else None for x in s2_f1_1000]}")
    print(f"  median = {median_s2_f1} ; eligibility floor {ELIGIBILITY_FLOOR} -> "
          f"{'ELIGIBLE' if eligible else 'INELIGIBLE'}", flush=True)

    # -------- remaining methods --------
    print("\n[2/5] S0 x20 ...", flush=True)
    for seed in S0_SEEDS:
        for b in BUDGETS:
            set_global_seed(seed)
            results["S0"].append(run_simple_trajectory(
                bundle, feats, lambda seed=seed: RandomSampler(seed=seed),
                budget=b, proxy_cfg=PROXY, target_prevalence=tgt,
                method="S0_random", extra={"seed": seed}))

    print("[3/5] S1 x3 ...", flush=True)
    for p in paraphrases:
        for b in BUDGETS:
            qv = qvecs[p["id"]]
            results["S1"].append(run_simple_trajectory(
                bundle, feats,
                lambda qv=qv, pid=p["id"]: QueryTopKSampler(pid, qv, feats.X_pool, feats.pool_ids),
                budget=b, proxy_cfg=PROXY, target_prevalence=tgt,
                method="S1_query_topk", extra={"query_id": p["id"]}))

    print("[4/5] S3 x10x3 ...", flush=True)
    for p in paraphrases:
        qv = qvecs[p["id"]]
        for seed in STOCH_SEEDS:
            set_global_seed(seed)
            results["S3"].append(run_feedback_trajectory(
                bundle, feats,
                lambda qv=qv, pid=p["id"], seed=seed: S3ExploreBalanced(pid, qv, seed=seed, proxy_cfg=PROXY),
                max_budget=1000, checkpoints=BUDGETS, proxy_cfg=PROXY, target_prevalence=tgt,
                method="S3_explore", extra={"query_id": p["id"], "seed": seed}))

    print("[5/5] FAST-LTS x10x3 ...", flush=True)
    for p in paraphrases:
        qv = qvecs[p["id"]]
        for seed in STOCH_SEEDS:
            set_global_seed(seed)
            results["FAST_LTS"].append(run_feedback_trajectory(
                bundle, feats,
                lambda qv=qv, pid=p["id"], seed=seed: FastLTS(pid, qv, seed=seed,
                    n_clusters=50, proxy_cfg=PROXY, cluster_labels=cluster_lbl),
                max_budget=1000, checkpoints=BUDGETS, proxy_cfg=PROXY, target_prevalence=tgt,
                method="FAST_LTS", extra={"query_id": p["id"], "seed": seed}))

    # ---------------- metrics helpers ----------------
    y_test = feats.y_test
    def f1pi_of(scores):
        """F1_pi at the frozen POOL (deployment) prevalence."""
        if scores is None:
            return None
        return float(f1_at_prevalence(y_test, np.asarray(scores), pool_prev, threshold=0.5))
    def f1_test_prev_of(scores):
        """Natural-TEST-prevalence F1 (reported separately, NOT the frozen F1_pi)."""
        if scores is None:
            return None
        return float(evaluate_predictions(y_test, np.asarray(scores), threshold=0.5).f1)
    def ap_of(scores):
        if scores is None:
            return None
        return float(evaluate_predictions(y_test, np.asarray(scores)).average_precision)

    # per (method,query,seed,budget) scores for bootstrap + diversity
    def scores_by(method_runs, is_feedback):
        out = defaultdict(lambda: defaultdict(dict))  # [query][seed][budget]=scores
        for r in method_runs:
            q = r.get("query_id"); s = r.get("seed")
            if is_feedback:
                for c in r["checkpoints"]:
                    if c.get("status") == "ok":
                        out[q][s][c["budget"]] = np.asarray(c["test_scores"], dtype=np.float32)
                    else:
                        out[q][s][c["budget"]] = None
            else:
                b = r.get("budget")
                out[q][s][b] = (np.asarray(r["test_scores"], dtype=np.float32)
                                if r.get("status") == "ok" else None)
        return out

    sc = {
        "S0": scores_by(results["S0"], False),
        "S1": scores_by(results["S1"], False),
        "S2": scores_by(results["S2"], True),
        "S3": scores_by(results["S3"], True),
        "FAST_LTS": scores_by(results["FAST_LTS"], True),
    }

    # ---- paired bootstraps: H1 (vs S0), H2 (vs S2), H3 (vs S3) ----
    # S0 has no query; pool all S0 seeds as the comparison set for H1.
    apf = lambda yy, ss: evaluate_predictions(yy, ss).average_precision
    # F1pi for the bootstrap = F1 at the frozen POOL prevalence (PREREG §5).
    f1f = lambda yy, ss: f1_at_prevalence(yy, ss, pool_prev, threshold=0.5)
    # natural test-prevalence F1, reported SEPARATELY (not the NI metric).
    f1testf = lambda yy, ss: evaluate_predictions(yy, ss, threshold=0.5).f1
    boot = {"note": "paired two-level bootstrap; F1pi = F1 at POOL prevalence "
                    f"({pool_prev:.5f}); AP (ITT) and F1pi reported side by side; "
                    "F1_test_prev reported separately; FAST-LTS seeds resampled; "
                    "deterministic method = single seed set",
            "pool_prevalence": float(pool_prev), "test_prevalence": float(test_prev),
            "by_query": {}}
    s0_by_seed_b = sc["S0"].get(None, {})  # S0 keyed by seed under query None
    for p in paraphrases:
        q = p["id"]
        boot["by_query"][q] = {}
        for b in BUDGETS:
            fast = {s: sc["FAST_LTS"][q][s].get(b) for s in sc["FAST_LTS"][q]}
            fast = {s: v for s, v in fast.items() if v is not None}
            s2 = {s: sc["S2"][q][s].get(b) for s in sc["S2"][q]}
            s2 = {s: v for s, v in s2.items() if v is not None}
            s3 = {s: sc["S3"][q][s].get(b) for s in sc["S3"][q]}
            s3 = {s: v for s, v in s3.items() if v is not None}
            s0 = {s: s0_by_seed_b[s].get(b) for s in s0_by_seed_b}
            s0 = {s: v for s, v in s0.items() if v is not None}
            nb = 2000 if b == 1000 else 500
            cell = {"seed_counts": {"fast": len(fast), "s2": len(s2),
                                    "s3": len(s3), "s0": len(s0)}}
            for other_name, other in (("S0", s0), ("S2", s2), ("S3", s3)):
                if fast and other:
                    for mk, mf in (("AP", apf), ("F1pi", f1f), ("F1testprev", f1testf)):
                        cell[f"FASTLTS_minus_{other_name}_{mk}"] = two_level_bootstrap_paired(
                            y_test, fast, other, ap_fn=mf, n_boot=nb, seed=0,
                            name_a="FAST_LTS", name_b=other_name)
            boot["by_query"][q][b] = cell

    # ---- exact pool-based diversity, all methods, all checkpoints ----
    cov = {"dataset": "cuad", "positive_kinds": kinds, "n_kinds": len(kinds),
           "pool_positive_items": N_pool_pos, "pool_kind_counts": pool_kind_counts,
           "by_method": {}, "method_summary": {}}
    all_runs = {"S0": results["S0"], "S1": results["S1"], "S2": results["S2"],
                "S3": results["S3"], "FAST_LTS": results["FAST_LTS"]}
    for method, runs in all_runs.items():
        recs = []
        for r in runs:
            is_fb = "checkpoints" in r
            if is_fb:
                for c in r["checkpoints"]:
                    if c.get("status") in (None, "budget_not_reached"):
                        continue
                    ids_cp = c.get("acquired_ids"); labs = c.get("acquired_labels")
                    if ids_cp is None:
                        continue
                    pkc, m = positive_kind_counts(ids_cp, labs, kinds_of_id, kinds)
                    rep = coverage_minus_expected(pkc, pool_kind_counts, N_pool_pos, m, kinds)
                    recs.append({"query_id": r.get("query_id"), "seed": r.get("seed"),
                                 "budget": c["budget"], "n_positive_items": m,
                                 "normalised_coverage": normalised_kind_coverage(pkc, kinds),
                                 "effective_n_kinds": effective_number_of_kinds(pkc),
                                 "coverage_minus_expected": rep["coverage_minus_expected"],
                                 "per_kind_counts": pkc})
            else:
                ids_cp = r.get("acquired_ids"); labs = r.get("acquired_labels")
                pkc, m = positive_kind_counts(ids_cp, labs, kinds_of_id, kinds)
                rep = coverage_minus_expected(pkc, pool_kind_counts, N_pool_pos, m, kinds)
                recs.append({"query_id": r.get("query_id"), "seed": r.get("seed"),
                             "budget": r.get("budget"), "n_positive_items": m,
                             "normalised_coverage": normalised_kind_coverage(pkc, kinds),
                             "effective_n_kinds": effective_number_of_kinds(pkc),
                             "coverage_minus_expected": rep["coverage_minus_expected"],
                             "per_kind_counts": pkc})
        cov["by_method"][method] = recs
        # per (query,seed) mean normalised coverage over budgets, then average
        by_traj = defaultdict(dict)
        for rec in recs:
            by_traj[(rec["query_id"], rec["seed"])][rec["budget"]] = rec
        tmc = []
        for traj, bb in by_traj.items():
            covs = [bb[b]["normalised_coverage"] for b in BUDGETS if b in bb]
            if covs:
                tmc.append(float(np.mean(covs)))
        cov["method_summary"][method] = {
            "n_trajectories": len(by_traj),
            "mean_normalised_coverage_over_budgets": float(np.mean(tmc)) if tmc else None}

    # ---- H2 diversity bootstrap: Delta mean-normalised-coverage FAST-LTS - S2 ----
    # paired over the (query,seed) trajectories: use per-trajectory mean-over-budgets
    # normalised coverage; FAST-LTS has 10 seeds, S2 is deterministic (1).
    def traj_mean_norm_cov(method, q):
        byseed = defaultdict(dict)
        for rec in cov["by_method"][method]:
            if rec["query_id"] != q:
                continue
            byseed[rec["seed"]][rec["budget"]] = rec["normalised_coverage"]
        vals = {}
        for s, bb in byseed.items():
            cc = [bb[b] for b in BUDGETS if b in bb]
            if cc:
                vals[s] = float(np.mean(cc))
        return vals

    def diversity_ci_fast_minus_s2(q, n_boot=2000, seed=0):
        fast = traj_mean_norm_cov("FAST_LTS", q)
        s2 = traj_mean_norm_cov("S2", q)
        if not fast or not s2:
            return None
        fast_v = np.array(list(fast.values())); s2_v = np.array(list(s2.values()))
        obs = float(fast_v.mean() - s2_v.mean())
        rng = np.random.default_rng(seed)
        diffs = []
        for _ in range(n_boot):
            fa = rng.choice(fast_v, size=len(fast_v), replace=True)
            sb = rng.choice(s2_v, size=len(s2_v), replace=True)
            diffs.append(fa.mean() - sb.mean())
        lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
        return {"observed_diff": obs, "ci95_lo": lo, "ci95_hi": hi,
                "excludes_zero": bool(lo > 0 or hi < 0),
                "n_fast": len(fast_v), "n_s2": len(s2_v)}

    # ---- H2 per-paraphrase verdict (frozen joint rule) ----
    # If S2 is INELIGIBLE (median S2 F1_pi@1000 < 0.25 at POOL prevalence), the
    # frozen protocol says H2 is NOT TESTED. We still record the descriptive
    # diversity / F1_pi deltas (exploratory), but DO NOT emit a pass/fail verdict.
    s2_ceiling = (cov["method_summary"].get("S2", {})
                  .get("mean_normalised_coverage_over_budgets"))
    h2 = {"eligible": eligible, "median_s2_f1pi_1000": median_s2_f1,
          "eligibility_floor": ELIGIBILITY_FLOOR, "ni_margin": NI_MARGIN,
          "prevalence_used": "pool", "pool_prevalence": float(pool_prev),
          "status": ("TESTED" if eligible else "NOT TESTED — INELIGIBLE"),
          "s2_mean_norm_coverage": s2_ceiling,
          "diversity_ceiling_note": (
              "S2 mean normalised coverage is at/near 1.0, so Δ(FAST-LTS−S2) "
              "diversity cannot be positive — the superiority half of H2 is "
              "unachievable by construction (an endpoint ceiling, not evidence "
              "against FAST-LTS). Descriptive only."),
          "per_paraphrase": {}, "n_pass": 0}
    for p in paraphrases:
        q = p["id"]
        div = diversity_ci_fast_minus_s2(q)
        f1cell = boot["by_query"][q][1000].get("FASTLTS_minus_S2_F1pi")
        cond_div = bool(div and div["ci95_lo"] > 0.0)
        cond_f1 = bool(f1cell and f1cell["ci95_lo"] > -NI_MARGIN)
        # a paraphrase "passes" ONLY when eligible AND both conditions hold
        passed = bool(eligible and cond_div and cond_f1)
        h2["per_paraphrase"][q] = {
            "diversity_delta": div,
            "f1pi_delta_1000": None if not f1cell else {
                "observed_diff": f1cell["observed_diff"], "ci95_lo": f1cell["ci95_lo"],
                "ci95_hi": f1cell["ci95_hi"]},
            "cond_diversity_lower>0": cond_div,
            "cond_f1pi_lower>-0.05": cond_f1,
            "passes": passed}
        if passed:
            h2["n_pass"] += 1
    # Overall verdict ONLY when eligible; otherwise the verdict is NOT TESTED.
    h2["overall_pass"] = (bool(h2["n_pass"] >= 2) if eligible else None)
    h2["verdict"] = ("H2 NOT TESTED — INELIGIBLE (median S2 F1_pi@1000 "
                     f"{median_s2_f1:.4f} < {ELIGIBILITY_FLOOR} at pool prevalence)"
                     if not eligible else
                     (f"H2 {'PASS' if h2['overall_pass'] else 'FAIL'} "
                      f"({h2['n_pass']}/3 paraphrases)"))
    h2["scope"] = "CUAD-only; a pass supports a CUAD-specific claim, not a general one"

    # ---- S0 aggregate (Wilson failure accounting) ----
    s0_agg = {}
    for b in BUDGETS:
        aps = [r.get("average_precision") for r in results["S0"] if r["budget"] == b]
        pos = [r["positives_found"] for r in results["S0"] if r["budget"] == b]
        a = aggregate_runs(aps, fallback_ap=fallback).as_dict()
        a["positives_found_mean"] = float(np.mean(pos))
        s0_agg[b] = a

    # ---- discovery @1000 per method (positives + AP + BOTH F1s) ----
    def _scores_for(method, b):
        """collect per-run test_scores at budget b for a method."""
        out = []
        for r in results[method]:
            if "checkpoints" in r:
                c = _cp(r, b)
                if c and c.get("status") == "ok" and c.get("test_scores") is not None:
                    out.append(np.asarray(c["test_scores"]))
            else:
                if r.get("budget") == b and r.get("status") == "ok" and r.get("test_scores") is not None:
                    out.append(np.asarray(r["test_scores"]))
        return out

    def disc(method):
        runs = results[method]
        if method in ("S0", "S1"):
            pos = [r["positives_found"] for r in runs if r["budget"] == 1000]
        else:
            pos = [_cp(r, 1000)["positives_found"] for r in runs if _cp(r, 1000)]
        scs = _scores_for(method, 1000)
        ap = [ap_of(s) for s in scs]
        f1pi = [f1pi_of(s) for s in scs]
        f1tp = [f1_test_prev_of(s) for s in scs]
        return {"mean_positives_1000": float(np.mean(pos)) if pos else None,
                "n_runs": len(pos),
                "mean_ap_1000": float(np.mean(ap)) if ap else None,
                "mean_f1_pool_prev_1000": float(np.mean(f1pi)) if f1pi else None,
                "mean_f1_test_prev_1000": float(np.mean(f1tp)) if f1tp else None}

    # ---- per-kind discovery curves (exploratory): mean acquired positives of
    # each kind at each budget, per method (from the diversity per_kind_counts) ----
    per_kind_curves = {}
    for method, recs in cov["by_method"].items():
        by_b = defaultdict(lambda: defaultdict(list))
        for rec in recs:
            for k in kinds:
                by_b[rec["budget"]][k].append(rec["per_kind_counts"].get(k, 0))
        per_kind_curves[method] = {
            str(b): {k: (float(np.mean(by_b[b][k])) if by_b[b][k] else 0.0) for k in kinds}
            for b in BUDGETS if b in by_b}

    prov = {"git": git_provenance(), "preregistration_commit": PREREG_COMMIT,
            "preregistration_sha256": file_sha256(ROOT / "docs/PREREGISTRATION.md"),
            "query_config_sha256": file_sha256(ROOT / "configs/queries_cuad_restrictive.yaml")}

    # ---- slim + save ----
    def slim(runs, fb):
        out = []
        for r in runs:
            rr = dict(r)
            if fb:
                rr["checkpoints"] = [{k: c[k] for k in c
                                      if k not in ("test_scores", "acquired_ids", "acquired_labels")}
                                     | {"acquired_n": len(c.get("acquired_ids", []))}
                                     for c in r["checkpoints"]]
            else:
                rr.pop("test_scores", None)
                rr["acquired_n"] = len(rr.pop("acquired_ids", [])); rr.pop("acquired_labels", None)
            out.append(rr)
        return out

    summary = {
        "oracle": "SIMULATED GOLD-LABEL ACQUISITION — NOT LLM LABELING",
        "dataset": "cuad", "version": "v2",
        "supersedes": "results/cuad (INVALID: wrong kind mapping + test-prevalence F1)",
        "metric_note": ("F1_pi is computed at the frozen POOL (deployment) prevalence "
                        f"{pool_prev:.5f}; F1_test_prev (natural test prevalence "
                        f"{test_prev:.5f}) is reported SEPARATELY and is NOT the frozen "
                        "NI metric. CUAD kind labels use exact question-id-suffix matching "
                        "(Competitive Restriction Exception maps to no kind)."),
        "provenance": prov, "distribution": dist,
        "pool_prevalence": float(pool_prev), "test_prevalence": float(test_prev),
        "budgets": BUDGETS,
        "eligibility": {"median_s2_f1pi_1000_pool_prev": median_s2_f1,
                        "s2_f1pi_1000_per_paraphrase": s2_f1_1000,
                        "floor": ELIGIBILITY_FLOOR, "eligible": eligible,
                        "prevalence_used": "pool"},
        "H2_verdict": h2,
        "s0_aggregate": s0_agg,
        "discovery_1000": {m: disc(m) for m in ("S0", "S1", "S2", "S3", "FAST_LTS")},
        "per_kind_discovery_curves": per_kind_curves,
        "diversity_method_summary": cov["method_summary"],
        "pool_kind_counts": pool_kind_counts, "pool_positive_items": N_pool_pos,
        "S0": slim(results["S0"], False), "S1": slim(results["S1"], False),
        "S2": slim(results["S2"], True), "S3": slim(results["S3"], True),
        "FAST_LTS": slim(results["FAST_LTS"], True),
        "run_time_s": time.perf_counter() - t_start,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (out_dir / "bootstrap.json").write_text(json.dumps(boot, indent=2, default=str))
    (out_dir / "coverage.json").write_text(json.dumps(cov, indent=2, default=str))
    # compact histories (for reproducible re-eval, like step3b)
    hist = {}
    for fam, runs in results.items():
        fam_hist = []
        for r in runs:
            if "checkpoints" in r:
                last = r["checkpoints"][-1]
                ids = last.get("acquired_ids"); labs = last.get("acquired_labels")
            else:
                ids = r.get("acquired_ids"); labs = r.get("acquired_labels")
            fam_hist.append({"method": r.get("method"), "query_id": r.get("query_id"),
                             "seed": r.get("seed"), "budget": r.get("budget"),
                             "acquired_ids": ids, "acquired_labels": labs})
        hist[fam] = fam_hist
    (out_dir / "acquisition_histories.json").write_text(json.dumps(hist, indent=2, default=str))

    print(f"\n=== CUAD v2 verdict ===")
    print(f"  pool_prev={pool_prev:.5f}  S2 F1_pi@1000 per paraphrase="
          f"{[round(x,4) if x is not None else None for x in s2_f1_1000]}")
    print(f"  median={median_s2_f1:.4f}  floor={ELIGIBILITY_FLOOR}  -> {h2['verdict']}")
    for q, d in h2["per_paraphrase"].items():
        dv = d["diversity_delta"]; f1 = d["f1pi_delta_1000"]
        if dv and f1:
            print(f"    {q}: div Δ={dv['observed_diff']:+.4f} "
                  f"CI[{dv['ci95_lo']:+.4f},{dv['ci95_hi']:+.4f}] | "
                  f"F1π Δ@1000={f1['observed_diff']:+.4f} "
                  f"CI[{f1['ci95_lo']:+.4f},{f1['ci95_hi']:+.4f}]"
                  + (f" -> PASS={d['passes']}" if eligible else "  (descriptive; H2 not tested)"))
    print(f"\n-> {out_dir}  ({summary['run_time_s']:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

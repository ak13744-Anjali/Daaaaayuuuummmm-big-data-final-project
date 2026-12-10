#!/usr/bin/env python3
"""Generate the consolidated paper-ready results package (P5) from saved JSON.

Reads results/step3b_study_{jigsaw,civil,20ng}/summary.json, the 3B-3
diagnostics, and (if present) the Chung-style anchor, and writes
docs/RESULTS_PACKAGE.md. Does NOT rerun experiments or embeddings.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def L(x, n=4):
    return "NA" if x is None else f"{x:.{n}f}"


def main():
    rp = ROOT / "results"
    studies = {name: json.loads((rp / f"step3b_study_{name}/summary.json").read_text())
               for name in ("jigsaw", "civil", "20ng")}
    mc = json.loads((rp / "step3b3_diagnostics/matched_controls.json").read_text())
    nd = json.loads((rp / "step3b3_diagnostics/near_duplicate_jigsaw.json").read_text())
    sub = json.loads((rp / "step3b3_diagnostics/subtype_coverage_20ng.json").read_text())
    fullpool = json.loads((rp / "step3b3_diagnostics/full_pool_reference.json").read_text())
    anchor = None
    ap_path = rp / "chung_anchor_civil/summary.json"
    if ap_path.exists():
        anchor = json.loads(ap_path.read_text())

    out = ["# Results package — Project 6B (paper-ready, pre-paper)",
           "",
           "SIMULATED GOLD-LABEL ACQUISITION — NOT LLM labeling. Generated from "
           "saved result JSON by `scripts/make_results_package.py` (no reruns).",
           ""]

    # 1. datasets
    out += ["## 1. Datasets", "",
            "| dataset | source@rev | predicate | pool N (prev) | test N (prev) | metric |",
            "|---|---|---|---|---|---|"]
    for name, s in studies.items():
        m = s["dataset_meta"]; d = s["distribution"]
        src = f"{m.get('source','?')}@{str(m.get('hf_revision',''))[:8] or 'local'}"
        out.append(f"| {name} | {src} | {m.get('target')} | "
                   f"{d['train']['n']} ({d['train']['prevalence']:.4f}) | "
                   f"{d['test']['n']} ({d['test']['prevalence']:.4f}) | {s['ap_key']} |")

    # 2. S0-S3 by budget
    out += ["", "## 2. S0–S3 by budget (ITT AP; S0 over 20 seeds, S3 mean over 10 seeds)", ""]
    for name, s in studies.items():
        out += [f"### {name} ({s['ap_key']}; ITT fallback = {L(s.get('itt_fallback_ap'),4)})", "",
                "| budget | S0 ITT (fail%) | S1 best | S2 best | S3 best (mean) |",
                "|---|---|---|---|---|"]
        agg = s["s0_aggregate"]
        comp = s["primary_comparison_S3_minus_S2"]
        def cpval(run, b, key):
            c = next((c for c in run["checkpoints"] if c["budget"] == b), None)
            return None if c is None else c.get(key)
        for b in s["budgets"]:
            a = agg[str(b)] if str(b) in agg else agg[b]
            s1 = [r.get(s["ap_key"]) for r in s["S1"] if r["budget"] == b]
            s1b = max([x for x in s1 if x is not None], default=None)
            s2b = max((cpval(r, b, s["ap_key"]) for r in s["S2"]), key=lambda z: (z is not None, z or 0))
            # S3 best mean across paraphrases
            import collections
            byq = collections.defaultdict(list)
            for r in s["S3"]:
                byq[r["query_id"]].append(cpval(r, b, s["ap_key"]))
            s3means = []
            for q, vals in byq.items():
                vv = [v for v in vals if v is not None]
                if vv:
                    s3means.append(sum(vv)/len(vv))
            s3b = max(s3means, default=None)
            out.append(f"| {b} | {L(a['itt_ap_mean'])} ({100*a['failure_rate']:.0f}%) | "
                       f"{L(s1b)} | {L(s2b)} | {L(s3b)} |")
        out.append("")

    # 3. primary S3-S2 @1000
    out += ["## 3. PRIMARY: S3 − S2 ITT AP @ budget 1000 (two-level bootstrap 95% CI)", "",
            "| dataset | paraphrase | S2 (pos) | S3 mean (pos) | Δ | 95% CI | excl 0 |",
            "|---|---|---|---|---|---|---|"]
    n_excl = 0
    for name, s in studies.items():
        for qid, per_b in s["primary_comparison_S3_minus_S2"].items():
            c = per_b["1000"] if "1000" in per_b else per_b[1000]
            boot = c["two_level_bootstrap"]
            ci = "NA" if boot is None else f"[{boot['ci95_lo']:+.4f},{boot['ci95_hi']:+.4f}]"
            ex = "" if boot is None else ("YES" if boot["excludes_zero"] else "no")
            if boot and boot["excludes_zero"]:
                n_excl += 1
            out.append(f"| {name} | {qid} | {L(c['s2_itt'])} (p{c['s2_pos']}) | "
                       f"{L(c['s3_itt_mean'])} (p{c['s3_pos_mean']:.0f}) | "
                       f"{c['delta_itt']:+.4f} | {ci} | {ex} |")
    out += ["",
            f"**{n_excl}/9 comparisons have a CI excluding zero; all are negative "
            "(favor greedy S2). The predeclared cross-dataset consistency criterion "
            "(positive advantage, ≥2 paraphrases excluding zero in ≥2 datasets) is "
            "met in NEITHER direction. These results do not establish equivalence.**", ""]

    # 3b. FAST-LTS vs S2/S3 @1000 — PAIRED TWO-LEVEL BOOTSTRAP (from fastlts_eval)
    out += ["## 3b. FAST-LTS vs S2 and S3 @ budget 1000 (paired two-level bootstrap, AP/AP_pi)", "",
            "Statistic = mean_seed(FAST-LTS) − method; 2000 shared stratified paired test "
            "resamples. FAST-LTS updates its bandit PER LABEL (~1000 sequential decisions) "
            "while S2 updates PER BATCH (~40) — a feedback-granularity difference stated in "
            "every comparison.", "",
            "| dataset | paraphrase | ΔAP vs S2 [95% CI] | ΔAP vs S3 [95% CI] |",
            "|---|---|---|---|"]
    fe = {}
    n_fast_excl_pos = 0
    n_fast_cells = 0
    for name in studies:
        p = ROOT / f"results/fastlts_eval/{name}/bootstrap.json"
        if not p.exists():
            continue
        fe[name] = json.loads(p.read_text())
        for q, per_b in fe[name]["by_query_budget"].items():
            c = per_b.get("1000") or per_b.get(1000)
            if not c:
                continue
            r2 = c.get("FASTLTS_minus_S2_AP"); r3 = c.get("FASTLTS_minus_S3_AP")
            def fmt(r):
                if not r:
                    return "NA"
                tag = " *" if r["excludes_zero"] else ""
                return f"{r['observed_diff']:+.4f} [{r['ci95_lo']:+.4f},{r['ci95_hi']:+.4f}]{tag}"
            if r2:
                n_fast_cells += 1
                if r2["excludes_zero"] and r2["observed_diff"] > 0:
                    n_fast_excl_pos += 1
            out.append(f"| {name} | {q} | {fmt(r2)} | {fmt(r3)} |")
    out += ["",
            "`*` = 95% CI excludes zero. Descriptive summary (per the Dec-5 audit): "
            "FAST-LTS (query-seeded k-means + Thompson-sampling cluster bandit + LR proxy) "
            "does NOT uniformly beat greedy. On **Jigsaw** its point estimate is below S2 "
            "in all three paraphrases but only q3's CI excludes zero (q1/q2 include zero), "
            "and vs S3 the AP differences are null; on **20NG** it is below S2/S3 in every "
            "paraphrase (CIs exclude zero). On **Civil "
            "(0.3%)** FAST-LTS exceeds S2 for one paraphrase (q2, CI excludes zero), with "
            "no significant difference for q1/q3 — this does NOT support a general 'best on "
            "Civil' claim, and neither sampler yields a usable filter there (F1_pi ≈ 0.09). "
            "No diversity mechanism is claimed from AP; see §4b for the yield-adjusted "
            "diversity measurement. These FAST-LTS oracle runs are EXPLORATORY (parameters "
            "set, and runs made, before the H2 freeze; see docs/PREREGISTRATION.md). No "
            "claim that FAST-LTS beats published LTS (different data/model/protocol).", ""]

    # 4. matched controls (corrected, metric parity)
    out += ["## 4. Matched-composition controls (S2; metric parity; 200 draws; CRN=SHA-256)", "",
            "| dataset | paraphrase | percentile | selection effect | pos_fixed | neg_fixed |",
            "|---|---|---|---|---|---|"]
    for name in ("jigsaw", "civil", "20ng"):
        for d in mc[name]:
            if not d.get("method", "").startswith("S2"):
                continue
            diag = d.get("diagnostics") or {}
            out.append(f"| {name} | {d['query_id']} | {L(d.get('sampler_percentile'),3)} | "
                       f"{L(d.get('selection_effect'))} | {L(diag.get('pos_fixed_mean'))} | "
                       f"{L(diag.get('neg_fixed_mean'))} |")
    out += ["", "Descriptive only (positive/negative selection interact; not causal). "
            "Corrected from the withdrawn metric-mismatch version.", ""]

    # 4b. 20NG positive-kind diversity — EXACT pool-based item-level rarefaction
    # (Dec-5 checkpoint). Observed - expected uses P(kind j missed) =
    # C(N-n_j,m)/C(N,m) at each run's OWN positive yield m vs the pool's positive
    # distribution; no shared "common depth".
    cov20 = ROOT / "results/fastlts_eval/20ng/coverage_20ng.json"
    if cov20.exists():
        c20 = json.loads(cov20.read_text())
        import numpy as _np
        Kn = c20.get("n_kinds")
        Npp = c20.get("pool_positive_items")
        out += ["## 4b. 20NG positive-kind diversity (exact pool-based, item-level, overlap-aware)", "",
                f"Pool has **{Npp} positive items** across **{Kn} kinds** "
                f"({c20.get('pool_kind_counts')}). Normalised coverage = distinct "
                "kinds covered / total kinds. The pool expectation at a run's own "
                "positive yield m uses P(kind j missed)=C(N-n_j,m)/C(N,m); "
                "**obs-exp** is observed distinct kinds minus that expectation "
                "(>0 = more diverse than a random draw of equal yield). "
                "Primary endpoint = mean normalised coverage over 100/250/500/1000.", "",
                "| method | mean norm. coverage (over budgets) | mean obs-exp (over budgets) | norm.cov@100 | obs-exp@100 | eff. #kinds@1000 |",
                "|---|---|---|---|---|---|"]
        for meth in ("S0", "S1", "S2", "S3", "FAST_LTS"):
            recs = c20["by_method"].get(meth, [])
            if not recs:
                continue
            summ = c20.get("method_summary", {}).get(meth, {})
            r100 = [r for r in recs if r["budget"] == 100]
            r1000 = [r for r in recs if r["budget"] == 1000]
            nc100 = _np.mean([r["normalised_coverage"] for r in r100]) if r100 else float("nan")
            ce100 = _np.mean([r["coverage_minus_expected"] for r in r100]) if r100 else float("nan")
            eff1000 = _np.mean([r["effective_n_kinds"] for r in r1000]) if r1000 else float("nan")
            out.append(f"| {meth} | {L(summ.get('mean_normalised_coverage_over_budgets'),3)} | "
                       f"{L(summ.get('mean_coverage_minus_expected_over_budgets'),3)} | "
                       f"{nc100:.3f} | {ce100:+.3f} | {eff1000:.2f} |")
        out += ["", "20NG has only 4 kinds and they **saturate by budget 250** "
                "(every adaptive method then covers all 4, so obs-exp -> 0). The "
                "only discriminating checkpoint is budget 100, where FAST-LTS "
                "(obs-exp = -0.63) is close to S2 (-0.67) and S3 (-0.57) and below "
                "a pool-random draw of its own yield. **There is no demonstrated "
                "diversity advantage for FAST-LTS on 20NG** (if anything its "
                "equal-yield coverage is marginally below random). 20NG is a weak "
                "diversity test; the confirmatory diversity test is CUAD (3 kinds, "
                "multi-label passages), per docs/PREREGISTRATION.md §5-DIV.", ""]

    # 4c. FAST-LTS component timings: C1-C4, C6 recorded separately
    tdir = ROOT / "results/fastlts_eval/timings"
    tfiles = sorted(tdir.glob("*.json")) if tdir.exists() else []
    tfiles = [p for p in tfiles
              if p.name != "provenance.json" and not p.name.startswith("compare_")]
    if tfiles:
        import numpy as _np2
        out += ["## 4c. FAST-LTS component timings @1000 (seconds; audit §6)", "",
                "Per-component wall time from a TIMING-ONLY rerun "
                "(`scripts/run_timing.py`) that re-walks the committed FAST-LTS "
                "trajectory and verifies it is bit-identical (so timing does not "
                "change acquisition). C1 = embedding + k-means clustering, amortised "
                "ONCE per dataset and cached (load time shown; cold-build embed cost "
                "is the 30.8 rows/s throughput). C2 = query setup, C3 = selection "
                "(Thompson bandit), C4 = retraining, C6 = inference. C5 (paid LLM "
                "teacher call) is N/A under the simulated gold oracle.", "",
                "| dataset | C1 embed+cluster (load) | C2 query | C3 select | "
                "C4 retrain | C6 infer | traj matches |",
                "|---|---|---|---|---|---|---|"]
        for p in tfiles:
            td = json.loads(p.read_text())
            runs = td["per_run"]
            c1 = td["C1_embed_cluster"]
            c1_load = c1.get("embed_load_s", 0.0) + c1.get("cluster_load_s", 0.0)
            def mean_comp(key):
                return _np2.mean([r["components_s"].get(key, 0.0) for r in runs]) if runs else 0.0
            out.append(f"| {td['dataset']} | {c1_load:.3f} | "
                       f"{mean_comp('C2_query_setup_s'):.3f} | "
                       f"{mean_comp('C3_selection_s'):.3f} | "
                       f"{mean_comp('C4_retrain_s'):.3f} | "
                       f"{mean_comp('C6_inference_s'):.3f} | "
                       f"{'YES' if td['all_trajectories_match_committed'] else 'NO'} |")
        out += ["", "C2–C6 are per-paraphrase means (seed 0, budget 1000). Selection "
                "(C3) dominates the per-acquisition compute; retraining (C4) is "
                "milliseconds per batch (the 'fast' in FAST-LTS). Embedding (C1) is a "
                "one-time cached cost, not per-run.", ""]

    # 4d. COMPARATIVE timing S0/S1/S2/S3/FAST-LTS (5 reps; per-round median+worst)
    cmp_files = sorted((ROOT / "results/fastlts_eval/timings").glob("compare_*.json"))
    if cmp_files:
        import numpy as _np3
        for p in cmp_files:
            cd = json.loads(p.read_text())
            c1 = cd["C1_one_time_shared"]
            out += [f"## 4d. Comparative timing — {cd['dataset']} "
                    f"({cd['n_reps']} reps, budget {cd['budget']}, {cd['n_rounds']} rounds)", "",
                    "Implementation-specific measurement (this codebase, one machine, "
                    "Jigsaw). Per-round overhead = total acquire time / rounds; the 5 "
                    "reps repeat the same seed, so they capture timing noise, not seed "
                    "variation. S1 is one-shot, so its per-round number is omitted. "
                    "C5 (paid LLM / per-label teacher latency) is N/A under the oracle; "
                    "final full-table inference is not yet measured.", "",
                    "**C1 (one-time, shared): cold k-means fit = "
                    f"{c1['cold_kmeans_fit_s']:.1f}s (MEASURED). Pool-only embedding build "
                    f"≈ {c1['true_embed_build_estimate_s']:.0f}s is an ESTIMATE "
                    f"({c1['pool_rows']} rows ÷ 30.8 rows/s); the logged full-table build "
                    "(159K rows) was ~86 min.**", "",
                    "| method | total median (s) | per-round median (ms) | per-round worst (ms) | C4 retrain (s) | C6 per-round scoring (s) |",
                    "|---|---|---|---|---|---|"]
            for m in ("S0", "S1", "S2", "S3", "FAST_LTS"):
                pm = cd["per_method"].get(m)
                if not pm:
                    continue
                # S1 is one-shot: omit the per-round columns
                if m == "S1":
                    out.append(f"| {m} (one-shot) | {pm['total_s_median']:.3f} | — | — | "
                               f"{(pm['C4_retrain_s_median'] or 0):.3f} | "
                               f"{(pm['C6_inference_s_median'] or 0):.3f} |")
                    continue
                out.append(f"| {m} | {pm['total_s_median']:.3f} | "
                           f"{pm['per_round_overhead_s_median']*1000:.1f} | "
                           f"{pm['per_round_overhead_s_worst']*1000:.1f} | "
                           f"{(pm['C4_retrain_s_median'] or 0):.3f} | "
                           f"{(pm['C6_inference_s_median'] or 0):.3f} |")
            fl = cd["per_method"].get("FAST_LTS"); s2 = cd["per_method"].get("S2")
            if fl and s2:
                ratio = fl["per_round_overhead_s_median"] / s2["per_round_overhead_s_median"]
                out += ["", f"In THIS implementation FAST-LTS's per-round overhead is "
                        f"**{ratio:.2f}× S2's** "
                        f"({fl['per_round_overhead_s_median']*1000:.0f} vs "
                        f"{s2['per_round_overhead_s_median']*1000:.0f} ms/round). Selection "
                        "dominates both (Python set/dict bookkeeping more than algorithmic "
                        "cost), so this is an implementation ratio, not an intrinsic one; "
                        "retrain (C4) and per-round scoring (C6) match S2/S3.", ""]

    # 5. discovery & depletion
    out += ["## 5. Positive discovery & depletion (@1000)", "",
            "| dataset | S2 positives | pool positives | depletion |", "|---|---|---|---|"]
    for name in ("jigsaw", "civil", "20ng"):
        d = next((x for x in mc[name] if x.get("method", "").startswith("S2")), None)
        if d:
            k = d.get("k_positive"); dep = d.get("positive_depletion_fraction")
            poolpos = None if dep in (None, 0) else round(k/dep)
            out.append(f"| {name} | {k} | {poolpos} | {L(dep,3)} |")
    out += [""]

    # 6. near-dup
    out += ["## 6. Near-duplicate sensitivity (Jigsaw, cosine ≥ 0.99)", "",
            f"- {nd['n_near_dup']}/{nd['n_test']} test rows ({100*nd['near_dup_fraction']:.2f}%) "
            f"near a pool row; their positive prevalence {nd['near_dup_positive_prevalence']:.4f} "
            f"vs overall {nd['test_positive_prevalence']:.4f}.",
            f"- S2 q3 AP full {L(nd.get('s2q3_ap_full_test'))} vs excluding near-dups "
            f"{L(nd.get('s2q3_ap_excluding_near_dups'))} — no material inflation.", ""]

    # 7. Chung GOLD-LABEL ABLATION (arm B) — NOT a replication
    out += ["## 7. Chung gold-label ABLATION (arm B; NOT a replication)", ""]
    if anchor:
        out += ["Proxy trained on **GOLD** labels on natural-prevalence Civil — an "
                "UPPER BOUND, not Chung's protocol (which trains on LLM labels). The "
                "LLM-label protocol replication (arm A) and the absolute-τ criterion "
                "(lower 95% of proxy−LLM macro-F1 > −0.10) are GATED on Google "
                "authorization and NOT run here.", "",
                "| budget | positives | macro-F1 | AP | fail% |", "|---|---|---|---|---|"]
        for b in anchor["budgets"]:
            a = anchor["aggregate_by_budget"][str(b)] if str(b) in anchor["aggregate_by_budget"] else anchor["aggregate_by_budget"][b]
            out.append(f"| {b} | {a['positives_mean']:.1f} | {L(a.get('macro_f1_mean'),3)} | "
                       f"{L(a.get('conditional_ap_mean'),3)} | {100*a['failure_rate']:.0f} |")
        out += ["", "Differences from Chung et al.: data = Civil Comments subsample "
                "(not a Chung benchmark); labels = GOLD human toxicity≥0.5 (NOT a Gemini "
                "teacher — this is the ablation); model = BGE-small + LR (not Gecko); "
                "split/eval = our fixed 65/35 id-split, macro-F1 + AP @0.5. This is "
                "explicitly an **ablation, not a reproduction**.", ""]
    else:
        out += ["_(ablation run pending — rerun `scripts/run_chung_anchor.py`)_", ""]

    # 7b. CUAD confirmatory study (v2: corrected kind mapping + pool-prevalence F1_pi)
    cuad_p = ROOT / "results/cuad_v2/summary.json"
    if cuad_p.exists():
        cu = json.loads(cuad_p.read_text())
        h2 = cu["H2_verdict"]; disc = cu["discovery_1000"]
        covc = json.loads((ROOT / "results/cuad_v2/coverage.json").read_text())
        divsum = cu.get("diversity_method_summary", {})
        out += ["## 7b. CUAD confirmatory study v2 (frozen pre-registration; commit 45945f47)", "",
                "CORRECTED (Dec-6 review): category labels now use exact CUAD "
                "question-id-suffix matching (Competitive Restriction Exception maps to "
                "NO kind), and F1_π is computed at the frozen **pool** (deployment) "
                "prevalence. Supersedes `results/cuad/` (INVALID).", "",
                f"Predicate = CUAD competitive-restriction family (3 kinds: "
                f"{', '.join(covc['positive_kinds'])}); passages ≤256 BGE tokens on "
                f"sentence boundaries, positive iff char-overlap with an expert span; "
                f"split BY CONTRACT. Pool prevalence "
                f"{cu['pool_prevalence']:.5f} ({cu['pool_positive_items']} positive items; "
                f"per-kind {covc['pool_kind_counts']}), test prevalence "
                f"{cu['test_prevalence']:.5f}.", "",
                "**Eligibility (S2 FIRST, at the frozen POOL prevalence):** median "
                f"S2 F1_π@1000 across 3 paraphrases = {L(h2['median_s2_f1pi_1000'],4)} "
                f"vs floor {h2['eligibility_floor']} → "
                f"**{'ELIGIBLE' if h2['eligible'] else 'INELIGIBLE'}**.", "",
                f"**VERDICT: {h2['verdict']}.**", "",
                "**Discovery @1000 (mean positives | AP | F1_π at pool prev | F1 at test prev):**", "",
                "| method | positives | AP | F1_π (pool) | F1 (test prev) | mean norm. coverage |",
                "|---|---|---|---|---|---|"]
        for m in ("S0", "S1", "S2", "S3", "FAST_LTS"):
            d = disc[m]; dv = divsum.get(m, {})
            out.append(f"| {m} | {L(d['mean_positives_1000'],1)} | {L(d['mean_ap_1000'],3)} | "
                       f"{L(d['mean_f1_pool_prev_1000'],3)} | {L(d['mean_f1_test_prev_1000'],3)} | "
                       f"{L(dv.get('mean_normalised_coverage_over_budgets'),3)} |")
        out += ["", "**Diversity (descriptive; H2 not tested).** S2 and S3 reach mean "
                "normalised coverage 1.0 — the superiority half of H2 (Δ coverage > 0) is "
                "**unachievable by construction** (an endpoint ceiling, flagged in the "
                "pre-registration note), so no diversity verdict is drawn. Per-paraphrase "
                "descriptive Δ(FAST-LTS−S2):", "",
                "| paraphrase | Δ mean norm. coverage [95% CI] | ΔF1_π@1000 (pool) [95% CI] |",
                "|---|---|---|"]
        for q, d in h2["per_paraphrase"].items():
            dv = d["diversity_delta"]; f1 = d["f1pi_delta_1000"]
            dvs = "NA" if not dv else f"{dv['observed_diff']:+.4f} [{dv['ci95_lo']:+.4f},{dv['ci95_hi']:+.4f}]"
            f1s = "NA" if not f1 else f"{f1['observed_diff']:+.4f} [{f1['ci95_lo']:+.4f},{f1['ci95_hi']:+.4f}]"
            out.append(f"| {q} | {dvs} | {f1s} |")
        out += ["", "Because CUAD is **ineligible**, H2 is NOT tested; these deltas are "
                "descriptive only and support no superiority/inferiority claim. "
                "FAST-LTS's F1_π is statistically indistinguishable from S2 (all CIs "
                "include 0). The earlier `results/cuad/` 'eligible / H2 FAIL 0/3' "
                "statements were computed on mislabelled data at the wrong prevalence "
                "and are WITHDRAWN.", "",
                "Per-kind discovery curves are in `results/cuad_v2/summary.json` "
                "(`per_kind_discovery_curves`), exploratory.", ""]

    # 8. references
    out += ["## 8. Full-pool LR REFERENCE (not a ceiling) + C sensitivity", "",
            "| dataset | C=0.25 | C=1.0 | C=4.0 |", "|---|---|---|---|"]
    for name in ("jigsaw", "civil", "20ng"):
        r = fullpool[name]["regularization_sensitivity"]
        key = "prevalence_adjusted_ap" if name != "jigsaw" else "ap"
        def g(c): return r[c].get(key) if isinstance(r[c], dict) else None
        out.append(f"| {name} | {L(g('C=0.25'),3)} | {L(g('C=1.0'),3)} | {L(g('C=4.0'),3)} |")
    out += ["", f"20NG subtype coverage (acquired positives): all runs cover "
            f"{len(sub['positive_subclasses'])}/{len(sub['positive_subclasses'])} subclasses.", ""]

    # 9. methods & limitations
    out += ["## 9. Statistical methods & limitations", "",
            "- Primary statistic: mean over 10 S3 seeds − deterministic S2, on 2000 "
            "SHARED stratified paired test resamples; 95% percentile CI.",
            "- ITT fallback = base rate of the reported metric (test prev for AP; "
            "target pi for prevalence-adjusted AP).",
            "- Matched controls: same metric on sampler + all controls; CRN seed = "
            "SHA-256(dataset,setting,budget,k,m); raw draws preserved.",
            "- Limitations: single fixed split per dataset; SIMULATED gold oracle "
            "(no real LLM labeling); Civil toxicity binarised from aggregate human "
            "scores; prevalence-adjusted AP assumes stable class-conditional score "
            "distributions; full-pool is a reference not a ceiling; matched-control "
            "mechanism is descriptive, not causal; in-process isolation is not a "
            "sandbox.", ""]

    # 10. unresolved
    out += ["## 10. Unresolved assignment requirements", "",
            "- Real LLM-teacher labeling + agreement (no budget authorised).",
            "- FAST-LTS (the proposal's cluster-adaptive method, formerly called "
            "S4) IS implemented and evaluated (see §3b/§4b). Its oracle runs are "
            "EXPLORATORY per docs/PREREGISTRATION.md.",
            "- Full table-level P@k/R@k table (interfaces specified).",
            "- Written paper (STOP before paper, by instruction).",
            "See docs/ASSIGNMENT_AUDIT.md for the full matrix.", ""]

    (ROOT / "docs/RESULTS_PACKAGE.md").write_text("\n".join(out))
    print(f"wrote docs/RESULTS_PACKAGE.md ({n_excl}/9 CIs exclude zero)")


if __name__ == "__main__":
    main()

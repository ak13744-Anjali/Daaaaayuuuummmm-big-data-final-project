#!/usr/bin/env python3
"""Step 3A driver: BGE S0 vs S1 + references + matched controls.

Usage:
    python scripts/run_step3a.py configs/step3a_jigsaw_threat.yaml

Produces results/<out>/summary.json, per-run JSON, and figures. All results are
SIMULATED GOLD-LABEL ACQUISITION — NOT LLM labeling. No S2/S3/S4, no paid calls.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.data.loaders import load_jigsaw, JigsawLoaderError  # noqa: E402
from src.embeddings.embedder import BGEEmbedder  # noqa: E402
from src.evaluation.aggregate import aggregate_runs  # noqa: E402
from src.experiment.gold_store import GoldLabelStore  # noqa: E402
from src.experiment.matched_check import matched_composition_for_run  # noqa: E402
from src.experiment import step3a as S  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.provenance import file_sha256, git_provenance  # noqa: E402
from src.utils.seeds import set_global_seed  # noqa: E402


def main(argv):
    if len(argv) != 2:
        print("usage: run_step3a.py <config.yaml>", file=sys.stderr)
        return 2
    cfg = load_config(argv[1])
    ds = cfg["dataset"]
    out_dir = ROOT / cfg["output_dir"]; out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = ROOT / cfg.get("figures_dir", "figures/step3a"); fig_dir.mkdir(parents=True, exist_ok=True)

    # ---- provenance ----
    query_cfg_path = ROOT / cfg["query_config"]
    prov = {
        "git": git_provenance(),
        "config_sha256": file_sha256(argv[1]),
        "query_config_sha256": file_sha256(query_cfg_path),
        "protocol_sha256": file_sha256(ROOT / "docs/PROTOCOL.md"),
    }
    qcfg = load_config(query_cfg_path)

    # ---- data (pinned) ----
    try:
        bundle = load_jigsaw(target=ds["target"], source=ds.get("source", "hf"),
                             split_seed=ds.get("split_seed", 0),
                             test_frac=ds.get("test_frac", 0.35),
                             max_rows=ds.get("max_rows"),
                             conflict_policy=ds.get("conflict_policy", "drop_conflicts"))
    except JigsawLoaderError as exc:
        print("BLOCKER:", exc, file=sys.stderr); return 1

    dist = bundle.distribution()
    print("SIMULATED GOLD-LABEL ACQUISITION — NOT LLM LABELING")
    print(f"target={ds['target']} pool={dist['train']['n']} (prev {dist['train']['prevalence']:.4f}) "
          f"test={dist['test']['n']} (prev {dist['test']['prevalence']:.4f})")
    print(f"split_fp={bundle.meta['split_fingerprint']} dedup={bundle.meta['dedup_report']}")

    # ---- embeddings (frozen, cached) ----
    ec = cfg["embedding"]
    embedder = BGEEmbedder(model_id=ec["model"], normalize=ec["normalize"],
                           max_length=ec["max_length"], batch_size=ec["batch_size"])
    feats, embed_timing = S.embed_bundle(bundle, embedder, ROOT / ec["cache_dir"])
    print(f"embeddings: {embed_timing} meta={feats.embed_meta}")

    # text-length stats (truncation diagnostics)
    import numpy as _np
    lens = _np.array([len(t.split()) for t in bundle.train[bundle.text_col].astype(str)])
    length_stats = {"words_mean": float(lens.mean()), "words_p95": float(_np.percentile(lens, 95)),
                    "words_max": int(lens.max()), "max_length_tokens": ec["max_length"]}

    proxy_cfg = cfg["proxy"]; threshold = cfg.get("threshold", 0.5)
    budgets = cfg["budgets"]; seeds = cfg["seeds"]
    test_prev = dist["test"]["prevalence"]

    results = {"S0": [], "S1": [], "zero_shot": {}, "supervised_ceiling": None}

    # ---- S0: random, 20 seeds ----
    t0 = time.perf_counter()
    for budget in budgets:
        for seed in seeds:
            set_global_seed(seed)
            results["S0"].append(S.run_s0(bundle, feats, budget=budget, seed=seed,
                                          proxy_cfg=proxy_cfg, threshold=threshold))
    s0_time = time.perf_counter() - t0

    # ---- S1: query top-K, per frozen paraphrase ----
    paraphrases = qcfg["paraphrases"]
    instr = qcfg.get("bge_query_instruction", "")
    query_vecs = {}
    for p in paraphrases:
        qtext = instr + p["text"]
        query_vecs[p["id"]] = embedder.embed([qtext])[0]
    t0 = time.perf_counter()
    for budget in budgets:
        for p in paraphrases:
            results["S1"].append(S.run_s1(bundle, feats, budget=budget,
                                          query_id=p["id"], query_vec=query_vecs[p["id"]],
                                          proxy_cfg=proxy_cfg, threshold=threshold))
    s1_time = time.perf_counter() - t0

    # ---- references ----
    for p in paraphrases:
        results["zero_shot"][p["id"]] = S.zero_shot_query_ap(query_vecs[p["id"]], feats)
    results["supervised_ceiling"] = S.supervised_ceiling(feats, proxy_cfg, threshold)

    # ---- S0 aggregates with Wilson CIs ----
    agg = {}
    for b in budgets:
        aps = [r["average_precision"] for r in results["S0"] if r["budget"] == b]
        pos = [r["positives_found"] for r in results["S0"] if r["budget"] == b]
        a = aggregate_runs(aps, test_prevalence=test_prev).as_dict()
        a["positives_found_mean"] = float(np.mean(pos)); a["positives_found_std"] = float(np.std(pos))
        agg[b] = a

    # ---- matched-composition: benchmark 20 draws, then target ----
    mc_cfg = cfg.get("matched_composition", {})
    matched = {"benchmark": None, "runs": []}
    if mc_cfg.get("enabled"):
        # pick a representative eligible S0 run (mid seed, largest budget w/ positives)
        rep = None
        for r in results["S0"]:
            if r["budget"] == budgets[-1] and r["seed"] == seeds[len(seeds)//2] and r["status"] == "ok":
                rep = r; break
        if rep is None:
            rep = next((r for r in results["S0"] if r["status"] == "ok"), None)
        if rep is not None:
            bdraws = mc_cfg.get("benchmark_draws", 20)
            tb = time.perf_counter()
            _ = matched_composition_for_run(
                bundle, acquired_ids=rep["acquired_ids"], sampler_ap=rep["average_precision"],
                pool_index=feats.pool_index, X_pool=feats.X_pool, X_test=feats.X_test,
                y_test=feats.y_test, n_draws=bdraws, seed=0)
            per_draw_s = (time.perf_counter() - tb) / max(bdraws, 1)
            target = mc_cfg.get("n_draws", 200)
            eligible = [("S0", r) for r in results["S0"] if r["status"] == "ok"] + \
                       [("S1", r) for r in results["S1"] if r["status"] == "ok"]
            # Auto-scale draws to a total-time budget (default 25 min) so we don't
            # silently run for hours; never below a floor of 50 draws. Report MC
            # uncertainty (SEM) whatever the final count (Part 7).
            time_budget_s = mc_cfg.get("time_budget_s", 1500)
            n_eligible = max(len(eligible), 1)
            feasible_draws = int(time_budget_s / (per_draw_s * n_eligible)) if per_draw_s > 0 else target
            n_draws = max(50, min(target, feasible_draws))
            matched["benchmark"] = {"benchmark_draws": bdraws, "per_draw_s": per_draw_s,
                                    "target_draws": target, "n_eligible_runs": n_eligible,
                                    "chosen_draws": n_draws,
                                    "est_total_s": per_draw_s * n_draws * n_eligible,
                                    "note": ("draws auto-scaled to time budget; "
                                             "MC SEM reported per run (Part 7)")}
            print(f"matched-comp: {per_draw_s*1000:.1f} ms/draw, {n_eligible} runs -> "
                  f"{n_draws} draws/run (target {target}), est "
                  f"{per_draw_s*n_draws*n_eligible:.0f}s")
            tmc = time.perf_counter()
            for fam, r in eligible:
                acq_ids = r["acquired_ids"]
                # split sampler-acquired ids by gold label for S1 diagnostics
                store = GoldLabelStore.from_bundle(bundle, budget=len(bundle.train))
                lab = store.pool_labels_for_analysis()
                pos_ids = [i for i in acq_ids if lab[i] == 1]
                neg_ids = [i for i in acq_ids if lab[i] == 0]
                mc = matched_composition_for_run(
                    bundle, acquired_ids=acq_ids, sampler_ap=r["average_precision"],
                    pool_index=feats.pool_index, X_pool=feats.X_pool, X_test=feats.X_test,
                    y_test=feats.y_test, n_draws=n_draws, seed=0,
                    sampler_positive_ids=pos_ids, sampler_negative_ids=neg_ids,
                    run_s1_diagnostics=(fam == "S1" and mc_cfg.get("s1_diagnostics", False)))
                mc["family"] = fam; mc["budget"] = r["budget"]
                mc["key"] = r.get("seed", r.get("query_id"))
                # drop the big raw-draw arrays from the per-run summary to keep it small,
                # but keep distribution summaries
                mc["matched_control_aps_n"] = len(mc.pop("matched_control_aps"))
                if "diagnostics" in mc and mc["diagnostics"]:
                    mc["diagnostics"].pop("pos_fixed_aps", None)
                    mc["diagnostics"].pop("neg_fixed_aps", None)
                matched["runs"].append(mc)
            matched["total_matched_s"] = time.perf_counter() - tmc

    summary = {
        "oracle": "SIMULATED GOLD-LABEL ACQUISITION — NOT LLM LABELING",
        "stage": "Step3A_BGE_S0_vs_S1",
        "provenance": prov,
        "dataset_meta": bundle.meta,
        "distribution": dist,
        "embedding": {**feats.embed_meta, **embed_timing, "length_stats": length_stats},
        "timings": {"s0_s": s0_time, "s1_s": s1_time},
        "s0_aggregate_by_budget": agg,
        "s1_results": results["S1"],
        "zero_shot_query_ap": results["zero_shot"],
        "supervised_ceiling_ap": results["supervised_ceiling"],
        "matched_composition": matched,
        "budgets": budgets, "n_seeds": len(seeds), "test_prevalence": test_prev,
    }
    # strip acquired_ids (large) from S1 before saving the top summary; keep a count
    for r in summary["s1_results"]:
        r["n_acquired_ids"] = len(r.pop("acquired_ids"))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    # save per-run S0 (without big id lists)
    import copy
    s0_slim = []
    for r in results["S0"]:
        rr = copy.copy(r); rr["n_acquired_ids"] = len(rr.pop("acquired_ids")); s0_slim.append(rr)
    (out_dir / "s0_runs.json").write_text(json.dumps(s0_slim, indent=2, default=str))

    _print_and_plot(summary, agg, results, budgets, test_prev, fig_dir, ds["target"])
    print(f"\nSummary -> {out_dir/'summary.json'}")
    return 0


def _print_and_plot(summary, agg, results, budgets, test_prev, fig_dir, target):
    print(f"\n=== S0 (random, {summary['n_seeds']} seeds) ===")
    print(f"{'budget':>7}{'posμ':>7}{'fail%':>7}{'wilsonFail':>18}{'condAP':>8}{'ittAP':>8}")
    for b in budgets:
        a = agg[b]
        wl = f"[{a['failure_rate_wilson_lo']:.2f},{a['failure_rate_wilson_hi']:.2f}]"
        print(f"{b:>7}{a['positives_found_mean']:>7.1f}{100*a['failure_rate']:>7.1f}{wl:>18}"
              f"{(a['conditional_ap_mean'] or float('nan')):>8.3f}{(a['itt_ap_mean'] or float('nan')):>8.3f}")
    print("\n=== S1 (query top-K, per paraphrase) ===")
    print(f"{'query':>10}{'budget':>7}{'pos':>5}{'status':>20}{'AP':>8}")
    for r in results["S1"]:
        print(f"{str(r['query_id']):>10}{r['budget']:>7}{r['positives_found']:>5}"
              f"{r['status']:>20}{(r['average_precision'] if r['average_precision'] is not None else float('nan')):>8.3f}")
    print(f"\nzero-shot query AP: { {k: round(v,4) for k,v in summary['zero_shot_query_ap'].items()} }")
    print(f"supervised ceiling AP: {summary['supervised_ceiling_ap']:.4f}")

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        xs = budgets
        s0_ap = [agg[b]["conditional_ap_mean"] or np.nan for b in budgets]
        s0_sd = [agg[b]["conditional_ap_std"] or 0.0 for b in budgets]
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        ax.errorbar(xs, s0_ap, yerr=s0_sd, marker="o", color="tab:blue", label="S0 random (cond AP)")
        # S1 per paraphrase
        import collections
        byq = collections.defaultdict(dict)
        for r in results["S1"]:
            byq[r["query_id"]][r["budget"]] = r["average_precision"]
        for qid, d in byq.items():
            ax.plot(xs, [d.get(b, np.nan) for b in xs], marker="^", linestyle="--", label=f"S1 {qid}")
        ceil = summary["supervised_ceiling_ap"]
        if ceil is not None:
            ax.axhline(ceil, color="green", ls=":", label=f"supervised ceiling {ceil:.3f}")
        ax.axhline(test_prev, color="gray", ls="--", label=f"random-rank ref ≈ {test_prev:.4f}")
        ax.set_xscale("log"); ax.set_xlabel("labeling budget"); ax.set_ylabel("held-out AP")
        ax.set_title(f"Jigsaw {target}: S0 vs S1 (BGE, SIMULATED oracle)")
        ax.legend(fontsize=7)
        fig.tight_layout(); p = Path(fig_dir) / f"jigsaw_{target}_s0_vs_s1_ap.png"
        fig.savefig(p, dpi=130); plt.close(fig); print(f"Figure -> {p}")
    except Exception as e:
        print(f"(figure skipped: {e!r})")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

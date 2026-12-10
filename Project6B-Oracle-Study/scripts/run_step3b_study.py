#!/usr/bin/env python3
"""Three-dataset S0-S3 study (Part 5). One dataset per invocation.

Usage:
    python scripts/run_step3b_study.py <jigsaw|civil|20ng>

Runs, on cached BGE embeddings (A1 features-only + A2 reconciliation):
  S0 random (20 seeds), S1 query top-K (3 paraphrases), S2 greedy (3 paraphrases),
  S3 explore (3 paraphrases x 10 seeds). Budgets 100/250/500/1000.
Primary endpoint: S3 - S2 at 1000 via two-level bootstrap. Prevalence-adjusted
AP for thinned datasets (civil 0.3%, 20ng 1%); ordinary AP for jigsaw natural.

SIMULATED GOLD-LABEL ACQUISITION — NOT LLM labeling. No paid calls, no remote.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.data.loaders import load_jigsaw, load_civil_comments, load_20newsgroups  # noqa: E402
from src.embeddings.embedder import BGEEmbedder  # noqa: E402
from src.evaluation.aggregate import aggregate_runs  # noqa: E402
from src.evaluation.bootstrap import two_level_bootstrap_s3_minus_s2  # noqa: E402
from src.evaluation.prevalence_ap import prevalence_adjusted_ap  # noqa: E402
from src.experiment import step3a as S3A  # noqa: E402
from src.experiment.step3b import run_feedback_trajectory, run_simple_trajectory  # noqa: E402
from src.sampling.feedback_samplers import S2GreedyFeedback, S3ExploreBalanced  # noqa: E402
from src.sampling.query_sampler import QueryTopKSampler  # noqa: E402
from src.sampling.random_sampler import RandomSampler  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.provenance import dataset_fingerprint, file_sha256, git_provenance  # noqa: E402
from src.utils.seeds import set_global_seed  # noqa: E402

DATASETS = {
    "jigsaw": dict(loader=lambda: load_jigsaw(target="threat", source="hf",
                                              conflict_policy="drop_conflicts"),
                   query_cfg="configs/queries_jigsaw_threat.yaml",
                   target_prev=None, out="results/step3b_study_jigsaw"),
    "civil": dict(loader=lambda: load_civil_comments(n_subsample=120000, subsample_seed=0,
                                                     split_seed=0, test_frac=0.35,
                                                     pool_target_prevalence=0.003, thinning_seed=0),
                  query_cfg="configs/queries_civil_comments_toxic.yaml",
                  target_prev=0.003, out="results/step3b_study_civil"),
    "20ng": dict(loader=lambda: load_20newsgroups(split_seed=0, test_frac=0.35,
                                                  pool_target_prevalence=0.01),
                 query_cfg="configs/queries_20newsgroups_rec.yaml",
                 target_prev=0.01, out="results/step3b_study_20ng"),
}
BUDGETS = [100, 250, 500, 1000]
S0_SEEDS = list(range(20))
S3_SEEDS = list(range(10))
PROXY = {"class_weight": "balanced", "C": 1.0, "max_iter": 1000}


def main(argv):
    if len(argv) != 2 or argv[1] not in DATASETS:
        print(f"usage: run_step3b_study.py <{'|'.join(DATASETS)}>", file=sys.stderr); return 2
    name = argv[1]; spec = DATASETS[name]
    out_dir = ROOT / spec["out"]; out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = ROOT / "figures/step3b"; fig_dir.mkdir(parents=True, exist_ok=True)
    tgt = spec["target_prev"]
    ap_key = "prevalence_adjusted_ap" if tgt is not None else "average_precision"

    bundle = spec["loader"]()
    dist = bundle.distribution(); test_prev = dist["test"]["prevalence"]
    qcfg = load_config(ROOT / spec["query_cfg"])
    prov = {"git": git_provenance(), "query_config_sha256": file_sha256(ROOT / spec["query_cfg"]),
            "protocol_sha256": file_sha256(ROOT / "docs/PROTOCOL.md")}
    print(f"SIMULATED GOLD-LABEL ACQUISITION — NOT LLM LABELING  [{name}]")
    print(f"pool={dist['train']['n']} (prev {dist['train']['prevalence']:.5f}) "
          f"test={dist['test']['n']} (prev {test_prev:.4f}) target_prev={tgt} ap_key={ap_key}")

    emb = BGEEmbedder(batch_size=64, max_length=256, device="cpu")
    feats, etime = S3A.embed_bundle(bundle, emb, ROOT / ".cache_embeddings")
    print(f"embeddings (cache): {etime}")

    paraphrases = qcfg["paraphrases"]; instr = qcfg.get("bge_query_instruction", "")
    qvecs = {p["id"]: emb.embed([instr + p["text"]])[0] for p in paraphrases}

    def metric(cp):
        """AP used for comparison: prevalence-adjusted if thinned, else ordinary."""
        v = cp.get(ap_key)
        return v

    # P0.1: ITT fallback = base rate of the REPORTED metric. For prevalence-
    # adjusted AP (thinned Civil/20NG) that is the TARGET prevalence (tgt), not
    # the test prevalence; for ordinary AP (Jigsaw) it is the test prevalence.
    fallback_ap = float(tgt) if tgt is not None else float(test_prev)

    def itt(cp):
        v = metric(cp)
        return v if v is not None else fallback_ap

    # Precompute cached k-means cluster labels ONCE (predicate-independent) for
    # FAST-LTS, reused across paraphrases/seeds.
    from src.embeddings.clustering import kmeans_labels
    from src.sampling.fast_lts import FastLTS
    cluster_lbl = kmeans_labels(
        feats.pool_ids, feats.X_pool, n_clusters=50,
        cache_dir=ROOT / ".cache_embeddings",
        dataset_key=f"{name}_{bundle.meta['split_fingerprint']}",
        embed_meta=feats.embed_meta)

    results = {"S0": [], "S1": [], "S2": [], "S3": [], "FAST_LTS": []}
    t0 = time.perf_counter()

    # S0 random: 20 seeds x budgets (single-shot per budget)
    for seed in S0_SEEDS:
        for b in BUDGETS:
            set_global_seed(seed)
            results["S0"].append(run_simple_trajectory(
                bundle, feats, lambda seed=seed: RandomSampler(seed=seed),
                budget=b, proxy_cfg=PROXY, target_prevalence=tgt,
                method="S0_random", extra={"seed": seed}))

    # S1 query top-K: 3 paraphrases x budgets
    for p in paraphrases:
        for b in BUDGETS:
            qv = qvecs[p["id"]]
            results["S1"].append(run_simple_trajectory(
                bundle, feats,
                lambda qv=qv, pid=p["id"]: QueryTopKSampler(pid, qv, feats.X_pool, feats.pool_ids),
                budget=b, proxy_cfg=PROXY, target_prevalence=tgt,
                method="S1_query_topk", extra={"query_id": p["id"]}))

    # S2 greedy: 3 paraphrases (anytime to 1000)
    for p in paraphrases:
        qv = qvecs[p["id"]]; set_global_seed(0)
        results["S2"].append(run_feedback_trajectory(
            bundle, feats, lambda qv=qv, pid=p["id"]: S2GreedyFeedback(pid, qv, seed=0, proxy_cfg=PROXY),
            max_budget=1000, checkpoints=BUDGETS, proxy_cfg=PROXY, target_prevalence=tgt,
            method="S2_greedy", extra={"query_id": p["id"]}))

    # S3 explore: 3 paraphrases x 10 seeds
    for p in paraphrases:
        qv = qvecs[p["id"]]
        for seed in S3_SEEDS:
            set_global_seed(seed)
            results["S3"].append(run_feedback_trajectory(
                bundle, feats,
                lambda qv=qv, pid=p["id"], seed=seed: S3ExploreBalanced(pid, qv, seed=seed, proxy_cfg=PROXY),
                max_budget=1000, checkpoints=BUDGETS, proxy_cfg=PROXY, target_prevalence=tgt,
                method="S3_explore", extra={"query_id": p["id"], "seed": seed}))

    # FAST-LTS: 3 paraphrases x 10 seeds (Thompson sampling is stochastic)
    for p in paraphrases:
        qv = qvecs[p["id"]]
        for seed in S3_SEEDS:
            set_global_seed(seed)
            results["FAST_LTS"].append(run_feedback_trajectory(
                bundle, feats,
                lambda qv=qv, pid=p["id"], seed=seed: FastLTS(pid, qv, seed=seed,
                    n_clusters=50, proxy_cfg=PROXY, cluster_labels=cluster_lbl),
                max_budget=1000, checkpoints=BUDGETS, proxy_cfg=PROXY, target_prevalence=tgt,
                method="FAST_LTS", extra={"query_id": p["id"], "seed": seed}))
    run_time = time.perf_counter() - t0

    def cp(run, b): return next(c for c in run["checkpoints"] if c["budget"] == b)

    # S0 aggregate (Wilson failure CIs) per budget
    s0_agg = {}
    for b in BUDGETS:
        aps = [metric(r) for r in results["S0"] if r["budget"] == b]
        pos = [r["positives_found"] for r in results["S0"] if r["budget"] == b]
        a = aggregate_runs(aps, fallback_ap=fallback_ap).as_dict()
        a["positives_found_mean"] = float(np.mean(pos))
        s0_agg[b] = a

    # Primary: S3 - S2 @1000 two-level bootstrap per paraphrase (prevalence-adj ap)
    ap_fn = ((lambda y, s: prevalence_adjusted_ap(y, s, tgt)) if tgt is not None else None)
    comparison = {}
    for p in paraphrases:
        qid = p["id"]
        s2run = next(r for r in results["S2"] if r["query_id"] == qid)
        s3runs = [r for r in results["S3"] if r["query_id"] == qid]
        per_b = {}
        for b in BUDGETS:
            s2c = cp(s2run, b); s3cs = [cp(r, b) for r in s3runs]
            s2_itt = itt(s2c); s3_itts = [itt(c) for c in s3cs]
            boot = None
            if b == 1000 and s2c.get("test_scores") and all(c.get("test_scores") for c in s3cs):
                s3_by_seed = {r["seed"]: cp(r, b)["test_scores"] for r in s3runs}
                boot = two_level_bootstrap_s3_minus_s2(
                    feats.y_test, s2c["test_scores"], s3_by_seed, ap_fn=ap_fn, n_boot=2000, seed=0)
            per_b[b] = {"s2_itt": s2_itt, "s2_pos": s2c.get("positives_found", 0),
                        "s3_itt_mean": float(np.mean(s3_itts)), "s3_itt_std": float(np.std(s3_itts)),
                        "s3_pos_mean": float(np.mean([c.get("positives_found", 0) for c in s3cs])),
                        "delta_itt": float(np.mean(s3_itts) - s2_itt),
                        "two_level_bootstrap": boot}
        comparison[qid] = per_b

    test_fp = dataset_fingerprint(bundle.test["id"].tolist(), bundle.test["text"].tolist(),
                                  bundle.test["label"].tolist())

    def slim(runs, feedback=False):
        out = []
        for r in runs:
            rr = dict(r)
            if feedback:
                rr["checkpoints"] = [{k: c[k] for k in c if k not in ("test_scores", "acquired_ids", "acquired_labels")}
                                     | {"acquired_ids_n": len(c.get("acquired_ids", []))} for c in r["checkpoints"]]
                rr["full_acquired_ids_n"] = len(rr.pop("full_acquired_ids", [])); rr.pop("full_acquired_labels", None)
            else:
                rr.pop("test_scores", None)
                rr["acquired_ids_n"] = len(rr.pop("acquired_ids", [])); rr.pop("acquired_labels", None)
            out.append(rr)
        return out

    summary = {
        "oracle": "SIMULATED GOLD-LABEL ACQUISITION — NOT LLM LABELING",
        "stage": f"Step3B-2_study_{name}", "dataset": name, "ap_key": ap_key,
        "target_prevalence": tgt, "test_prevalence": test_prev,
        "itt_fallback_ap": fallback_ap,
        "provenance": prov, "dataset_meta": bundle.meta, "distribution": dist,
        "embedding": {**feats.embed_meta, **etime}, "test_label_fingerprint": test_fp,
        "budgets": BUDGETS, "s0_seeds": len(S0_SEEDS), "s3_seeds": len(S3_SEEDS),
        "bootstrap": {"n_boot": 2000, "seed": 0,
                      "statistic": "mean_S3seed_AP - deterministic_S2_AP; paired shared stratified test resamples"},
        "s0_aggregate": s0_agg,
        "primary_comparison_S3_minus_S2": comparison,
        "S0": slim(results["S0"]), "S1": slim(results["S1"]),
        "S2": slim(results["S2"], feedback=True), "S3": slim(results["S3"], feedback=True),
        "FAST_LTS": slim(results["FAST_LTS"], feedback=True),
        "fast_lts_n_clusters": 50,
        "run_time_s": run_time,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    # compact acquisition histories: ids + gold labels per run
    hist = {}
    for fam, runs in results.items():
        fam_hist = []
        for r in runs:
            ids = r.get("full_acquired_ids", r.get("acquired_ids"))
            labs = r.get("full_acquired_labels", r.get("acquired_labels"))
            fam_hist.append({"method": r.get("method"), "query_id": r.get("query_id"),
                             "seed": r.get("seed"), "budget": r.get("budget"),
                             "acquired_ids": ids, "acquired_labels": labs})
        hist[fam] = fam_hist
    (out_dir / "acquisition_histories.json").write_text(json.dumps(hist, indent=2, default=str))

    _report(name, summary, results, cp, metric, test_prev, fig_dir, ap_key)
    print(f"\nSummary -> {out_dir/'summary.json'}")
    return 0


def _report(name, summary, results, cp, metric, test_prev, fig_dir, ap_key):
    import collections
    print(f"\n=== [{name}] S0 random (20 seeds) — {ap_key} ===")
    for b in summary["budgets"]:
        a = summary["s0_aggregate"][b]
        print(f"  b{b}: posμ={a['positives_found_mean']:.1f} fail={100*a['failure_rate']:.0f}% "
              f"condAP={(a['conditional_ap_mean'] or float('nan')):.3f}(n={a['n_success']}) ITT={a['itt_ap_mean']:.3f}")
    print(f"=== [{name}] PRIMARY S3-S2 @1000 (two-level bootstrap) ===")
    for qid, per_b in summary["primary_comparison_S3_minus_S2"].items():
        c = per_b[1000]; boot = c["two_level_bootstrap"]
        bs = "boot=NA" if boot is None else f"Δ={boot['observed_diff']:+.4f} CI=[{boot['ci95_lo']:+.4f},{boot['ci95_hi']:+.4f}] excl0={boot['excludes_zero']}"
        print(f"  {qid:>10}: S2={c['s2_itt']:.3f}(p{c['s2_pos']}) S3={c['s3_itt_mean']:.3f}(p{c['s3_pos_mean']:.1f}) {bs}")

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        budgets = summary["budgets"]
        fig, ax = plt.subplots(figsize=(7, 4.4))
        # S0 mean conditional AP
        s0 = [summary["s0_aggregate"][b]["conditional_ap_mean"] or np.nan for b in budgets]
        ax.plot(budgets, s0, marker="o", color="black", label="S0 random (condAP)")
        colors = {"q1": "tab:blue", "q2": "tab:orange", "q3": "tab:green"}
        def cof(qid): return colors.get(qid[:2], "gray")
        byq = collections.defaultdict(list)
        for r in results["S3"]: byq[r["query_id"]].append(r)
        for r in results["S2"]:
            ap = [metric(cp(r, b)) or np.nan for b in budgets]
            ax.plot(budgets, ap, marker="s", color=cof(r["query_id"]), label=f"S2 {r['query_id']}")
        for qid, runs in byq.items():
            means = [np.nanmean([metric(cp(r, b)) if metric(cp(r, b)) is not None else np.nan for r in runs]) for b in budgets]
            ax.plot(budgets, means, marker="^", ls="--", color=cof(qid), label=f"S3 {qid}")
        # random-rank reference = the prevalence AP is standardized to:
        # target prevalence for thinned (prevalence-adjusted) AP, else test prev.
        ref = summary["target_prevalence"] if summary["target_prevalence"] is not None else test_prev
        ax.axhline(ref, color="gray", ls=":", label=f"rand-rank ref≈{ref:.4f}")
        ax.set_xscale("log"); ax.set_xlabel("budget"); ax.set_ylabel(ap_key)
        ax.set_title(f"{name}: S0/S2/S3 ({ap_key}, SIMULATED oracle)")
        ax.legend(fontsize=6, ncol=2); fig.tight_layout()
        p = Path(fig_dir) / f"{name}_s0_s2_s3.png"; fig.savefig(p, dpi=130); plt.close(fig)
        print(f"Figure -> {p}")
    except Exception as e:
        print(f"(figure skipped: {e!r})")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

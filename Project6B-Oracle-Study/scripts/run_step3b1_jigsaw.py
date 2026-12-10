#!/usr/bin/env python3
"""Stage 3B-1: initial S2 vs S3 comparison on cached Jigsaw `threat` embeddings.

A1 features-only interface + A2 authoritative reconciliation + A4 raw artifacts.
S2 is deterministic (one trajectory per paraphrase). S3 runs 10 seeds per
paraphrase. Evaluates anytime checkpoints 100/250/500/1000. Primary comparison:
S3 - S2 in ITT AP at budget 1000, per paraphrase, with shared stratified
test-set bootstrap.

SIMULATED GOLD-LABEL ACQUISITION — NOT LLM labeling. No paid calls, no remote.

Usage: python scripts/run_step3b1_jigsaw.py configs/step3b_jigsaw_threat.yaml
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
from src.experiment import step3a as S3A  # noqa: E402
from src.experiment.step3b import run_feedback_trajectory  # noqa: E402
from src.sampling.feedback_samplers import S2GreedyFeedback, S3ExploreBalanced  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.provenance import file_sha256, git_provenance  # noqa: E402
from src.utils.seeds import set_global_seed  # noqa: E402


def itt_ap(checkpoint, test_prev):
    """ITT AP: use AP if the proxy trained, else the random-rank fallback
    (theoretical E[AP] ~= test prevalence) — kept distinct from realized AP."""
    ap = checkpoint.get("average_precision")
    return ap if (ap is not None) else float(test_prev)


def bootstrap_diff_ci(scores_a, scores_b, y_test, *, n_boot=1000, seed=0):
    """Shared stratified test-item bootstrap of AP(a) - AP(b).

    Resamples test items (same resample applied to both score vectors) so the
    comparison uses consistent test records. Returns (mean, lo, hi) over 95%.
    """
    from sklearn.metrics import average_precision_score
    y = np.asarray(y_test).astype(int)
    pos_idx = np.where(y == 1)[0]; neg_idx = np.where(y == 0)[0]
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        bp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        bn = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        bidx = np.concatenate([bp, bn])
        yb = y[bidx]
        if len(np.unique(yb)) < 2:
            continue
        ap_a = average_precision_score(yb, np.asarray(scores_a)[bidx])
        ap_b = average_precision_score(yb, np.asarray(scores_b)[bidx])
        diffs.append(ap_a - ap_b)
    diffs = np.array(diffs)
    return float(diffs.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def main(argv):
    if len(argv) != 2:
        print("usage: run_step3b1_jigsaw.py <config.yaml>", file=sys.stderr); return 2
    cfg = load_config(argv[1])
    ds = cfg["dataset"]
    out_dir = ROOT / cfg["output_dir"]; out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = ROOT / cfg.get("figures_dir", "figures/step3b"); fig_dir.mkdir(parents=True, exist_ok=True)

    prov = {"git": git_provenance(), "config_sha256": file_sha256(argv[1]),
            "query_config_sha256": file_sha256(ROOT / cfg["query_config"]),
            "protocol_sha256": file_sha256(ROOT / "docs/PROTOCOL.md")}
    qcfg = load_config(ROOT / cfg["query_config"])

    try:
        bundle = load_jigsaw(target=ds["target"], source=ds.get("source", "hf"),
                             split_seed=ds.get("split_seed", 0),
                             test_frac=ds.get("test_frac", 0.35),
                             conflict_policy=ds.get("conflict_policy", "drop_conflicts"))
    except JigsawLoaderError as exc:
        print("BLOCKER:", exc, file=sys.stderr); return 1

    dist = bundle.distribution(); test_prev = dist["test"]["prevalence"]
    print("SIMULATED GOLD-LABEL ACQUISITION — NOT LLM LABELING")
    print(f"pool={dist['train']['n']} (prev {dist['train']['prevalence']:.4f}) "
          f"test={dist['test']['n']} (prev {test_prev:.4f}) fp={bundle.meta['split_fingerprint']}")

    ec = cfg["embedding"]
    embedder = BGEEmbedder(model_id=ec["model"], normalize=ec["normalize"],
                           max_length=ec["max_length"], batch_size=ec["batch_size"])
    feats, embed_timing = S3A.embed_bundle(bundle, embedder, ROOT / ec["cache_dir"])
    print(f"embeddings (cache): {embed_timing}")

    proxy_cfg = cfg["proxy"]; threshold = cfg.get("threshold", 0.5)
    budgets = cfg["budgets"]; max_budget = cfg["max_budget"]
    paraphrases = qcfg["paraphrases"]; instr = qcfg.get("bge_query_instruction", "")
    qvecs = {p["id"]: embedder.embed([instr + p["text"]])[0] for p in paraphrases}

    results = {"S2": [], "S3": []}
    t0 = time.perf_counter()
    for p in paraphrases:
        qid = p["id"]; qv = qvecs[qid]
        # S2 deterministic (single trajectory)
        set_global_seed(0)
        results["S2"].append(run_feedback_trajectory(
            bundle, feats, lambda qv=qv, qid=qid: S2GreedyFeedback(qid, qv, seed=0, proxy_cfg=proxy_cfg),
            max_budget=max_budget, checkpoints=budgets, proxy_cfg=proxy_cfg,
            threshold=threshold, method="S2_greedy", extra={"query_id": qid}))
        # S3 10 seeds
        for seed in cfg["s3_seeds"]:
            set_global_seed(seed)
            results["S3"].append(run_feedback_trajectory(
                bundle, feats,
                lambda qv=qv, qid=qid, seed=seed: S3ExploreBalanced(qid, qv, seed=seed, proxy_cfg=proxy_cfg),
                max_budget=max_budget, checkpoints=budgets, proxy_cfg=proxy_cfg,
                threshold=threshold, method="S3_explore", extra={"query_id": qid, "seed": seed}))
    run_time = time.perf_counter() - t0

    # ---- primary comparison: S3 - S2 via two-level bootstrap, ALL checkpoints ----
    def cp(run, b): return next(c for c in run["checkpoints"] if c["budget"] == b)
    from src.evaluation.bootstrap import two_level_bootstrap_s3_minus_s2
    y_test = feats.y_test
    comparison = {}
    for p in paraphrases:
        qid = p["id"]
        s2run = next(r for r in results["S2"] if r["query_id"] == qid)
        s3runs = [r for r in results["S3"] if r["query_id"] == qid]
        per_budget = {}
        for b in budgets:
            s2_cp = cp(s2run, b)
            s3cps = [cp(r, b) for r in s3runs]
            s2_itt = itt_ap(s2_cp, test_prev)
            s3_itts = [itt_ap(c, test_prev) for c in s3cps]
            s2_pos = s2_cp.get("positives_found", 0)
            s3_pos = [c.get("positives_found", 0) for c in s3cps]
            # Two-level bootstrap at the PRIMARY ENDPOINT (budget 1000) only —
            # it is the predeclared comparison and the 2000-resample bootstrap is
            # expensive; other checkpoints report ITT means (supporting curves).
            boot = None
            if b == 1000 and s2_cp.get("test_scores") and all(c.get("test_scores") for c in s3cps):
                s3_by_seed = {r["seed"]: cp(r, b)["test_scores"] for r in s3runs}
                boot = two_level_bootstrap_s3_minus_s2(
                    y_test, s2_cp["test_scores"], s3_by_seed, n_boot=2000, seed=0)
            per_budget[b] = {
                "s2_itt_ap": s2_itt, "s2_positives": s2_pos,
                "s3_itt_ap_mean": float(np.mean(s3_itts)),
                "s3_itt_ap_std": float(np.std(s3_itts)),
                "s3_positives_mean": float(np.mean(s3_pos)),
                "s3_minus_s2_itt_mean": float(np.mean(s3_itts) - s2_itt),
                "two_level_bootstrap": boot,  # None if any run failed to train
            }
        comparison[qid] = per_budget

    # drop heavy test_scores from the saved checkpoints into a side file; keep
    # everything else inline (A4: raw preserved, just partitioned).
    def strip_scores(runs):
        slim = []
        for r in runs:
            rr = dict(r); rr["checkpoints"] = []
            for c in r["checkpoints"]:
                cc = dict(c); cc.pop("test_scores", None)
                cc["acquired_ids_n"] = len(cc.pop("acquired_ids", []))
                cc.pop("acquired_labels", None)
                rr["checkpoints"].append(cc)
            rr["full_acquired_ids_n"] = len(rr.pop("full_acquired_ids", []))
            rr.pop("full_acquired_labels", None)
            slim.append(rr)
        return slim

    from src.utils.provenance import dataset_fingerprint as _dfp
    test_fp = _dfp(bundle.test["id"].tolist(), bundle.test["text"].tolist(),
                   bundle.test["label"].tolist())
    summary = {
        "oracle": "SIMULATED GOLD-LABEL ACQUISITION — NOT LLM LABELING",
        "stage": "Step3B-2_S2_vs_S3_jigsaw_threat_v2_corrected",
        "version": "v2_coldstart_corrected",
        "provenance": prov, "dataset_meta": bundle.meta, "distribution": dist,
        "embedding": {**feats.embed_meta, **embed_timing},
        "test_prevalence": test_prev, "budgets": budgets,
        "test_label_fingerprint": test_fp,
        "bootstrap": {"n_boot": 2000, "seed": 0,
                      "statistic": "mean_S3seed_AP - deterministic_S2_AP; paired shared stratified test resamples"},
        "primary_comparison_S3_minus_S2": comparison,  # per paraphrase x budget
        "primary_endpoint": "S3-S2 ITT AP @ budget 1000",
        "S2": strip_scores(results["S2"]), "S3": strip_scores(results["S3"]),
        "run_time_s": run_time,
        "note": "v2 corrected S3 cold-start (19/6) + two-level bootstrap; matched controls + near-dup deferred to 3B-3",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    # A4 raw artifacts, split into:
    #  - acquisition_histories.json (SMALL, committable): the essential raw —
    #    full ordered acquired ids + gold labels per trajectory + per-checkpoint
    #    positive/negative counts + metrics (NO 55K test-score vectors).
    #  - raw_trajectories.json (LARGE, gitignored): adds per-checkpoint
    #    test_scores for exact reevaluation; regenerable from histories + cache.
    # Per-trajectory revision/provenance block (A4: model/dataset/split/query/
    # protocol/source revisions attached to EACH raw trajectory so it is
    # self-contained for reproduction).
    revisions = {
        "model": feats.embed_meta.get("model"),
        "model_revision": feats.embed_meta.get("revision"),
        "tokenizer_revision": feats.embed_meta.get("tokenizer_revision"),
        "pooling": feats.embed_meta.get("pooling"),
        "dataset_source": bundle.meta.get("source"),
        "dataset_hf_revision": bundle.meta.get("hf_revision"),
        "split_fingerprint": bundle.meta.get("split_fingerprint"),
        "dataset_manifest": bundle.meta.get("dataset_manifest"),
        "query_config_sha256": prov["query_config_sha256"],
        "protocol_sha256": prov["protocol_sha256"],
        "config_sha256": prov["config_sha256"],
        "git_commit": prov["git"].get("commit"),
        "git_dirty": prov["git"].get("dirty"),
        "git_diff_sha256": prov["git"].get("diff_sha256"),
    }
    histories = {"S2": [], "S3": []}
    for fam in ("S2", "S3"):
        for r in results[fam]:
            h = {k: r[k] for k in ("method", "query_id", "max_budget",
                                    "reconciled", "store_stats", "oracle")}
            h["revisions"] = revisions
            if "seed" in r:
                h["seed"] = r["seed"]
            h["full_acquired_ids"] = r["full_acquired_ids"]
            h["full_acquired_labels"] = r["full_acquired_labels"]
            h["checkpoints"] = [{k: c[k] for k in c if k != "test_scores"}
                                for c in r["checkpoints"]]
            histories[fam].append(h)
    (out_dir / "acquisition_histories.json").write_text(json.dumps(histories, indent=2, default=str))
    (out_dir / "raw_trajectories.json").write_text(json.dumps(
        {"S2": results["S2"], "S3": results["S3"]}, indent=2, default=str))

    _report(summary, results, budgets, test_prev, fig_dir, cp)
    print(f"\nSummary -> {out_dir/'summary.json'}  (raw -> raw_trajectories.json)")
    return 0


def _report(summary, results, budgets, test_prev, fig_dir, cp):
    print("\n=== S2 greedy (deterministic) — AP by budget, per paraphrase ===")
    for r in results["S2"]:
        row = " ".join(f"b{c['budget']}:{'NA' if c.get('average_precision') is None else round(c['average_precision'],3)}(p{c.get('positives_found')})"
                       for c in r["checkpoints"])
        print(f"  {r['query_id']:>10}: {row}")
    print("=== S3 explore (mean over 10 seeds) — AP by budget, per paraphrase ===")
    import collections
    byq = collections.defaultdict(list)
    for r in results["S3"]:
        byq[r["query_id"]].append(r)
    for qid, runs in byq.items():
        row = []
        for b in budgets:
            aps = [cp(r, b).get("average_precision") for r in runs]
            aps = [a for a in aps if a is not None]
            pos = np.mean([cp(r, b)["positives_found"] for r in runs])
            row.append(f"b{b}:{'NA' if not aps else round(np.mean(aps),3)}(p{pos:.1f})")
        print(f"  {qid:>10}: {' '.join(row)}")
    print("\n=== PRIMARY: S3 - S2 @ budget 1000 (two-level bootstrap, per paraphrase) ===")
    comp = summary["primary_comparison_S3_minus_S2"]
    for qid, per_b in comp.items():
        c = per_b[1000]
        boot = c["two_level_bootstrap"]
        if boot is None:
            bs = " boot=NA(single_class_failure in some run)"
        else:
            bs = f" boot Δ={boot['observed_diff']:+.4f} CI=[{boot['ci95_lo']:+.4f},{boot['ci95_hi']:+.4f}] excl0={boot['excludes_zero']}"
        print(f"  {qid:>10}: S2_itt={c['s2_itt_ap']:.3f}(p{c['s2_positives']}) "
              f"S3_itt={c['s3_itt_ap_mean']:.3f}±{c['s3_itt_ap_std']:.3f}"
              f"(p{c['s3_positives_mean']:.1f}) Δitt={c['s3_minus_s2_itt_mean']:+.3f}{bs}")

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        import collections as _c
        fig, ax = plt.subplots(figsize=(7, 4.4))
        byq2 = _c.defaultdict(list)
        for r in results["S3"]:
            byq2[r["query_id"]].append(r)
        colors = {"q1_plain": "tab:blue", "q2_intent": "tab:orange", "q3_direct": "tab:green"}
        for r in results["S2"]:
            qid = r["query_id"]
            ap = [cp(r, b).get("average_precision") or np.nan for b in budgets]
            ax.plot(budgets, ap, marker="o", color=colors.get(qid, "k"), label=f"S2 {qid}")
        for qid, runs in byq2.items():
            means = []
            for b in budgets:
                aps = [cp(r, b).get("average_precision") for r in runs if cp(r, b).get("average_precision") is not None]
                means.append(np.mean(aps) if aps else np.nan)
            ax.plot(budgets, means, marker="^", ls="--", color=colors.get(qid, "gray"), label=f"S3 {qid}")
        ax.axhline(test_prev, color="gray", ls=":", label=f"random-rank ref ≈ {test_prev:.4f}")
        ax.set_xscale("log"); ax.set_xlabel("budget"); ax.set_ylabel("held-out AP")
        ax.set_title("Jigsaw threat: S2 vs S3 (BGE, SIMULATED oracle)")
        ax.legend(fontsize=6, ncol=2); fig.tight_layout()
        p = Path(fig_dir) / "jigsaw_threat_s2_vs_s3_ap.png"; fig.savefig(p, dpi=130); plt.close(fig)
        print(f"Figure -> {p}")
    except Exception as e:
        print(f"(figure skipped: {e!r})")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

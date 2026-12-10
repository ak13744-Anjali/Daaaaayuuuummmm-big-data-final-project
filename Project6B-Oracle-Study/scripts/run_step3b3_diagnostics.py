#!/usr/bin/env python3
"""Stage 3B-3 diagnostics (runnable from cached embeddings + saved histories).

Implements the cheap, decision-relevant diagnostics:
  1. Jigsaw near-duplicate test-set sensitivity (cosine >= 0.99 to a pool row):
     count, positive prevalence, and AP recomputed excluding them (S2 q3 @1000).
  2. 20 Newsgroups positive-subtype coverage among S2/S3 acquired positives.
  3. Full-pool LR reference + small regularization (C) sensitivity, per dataset.
  4. Matched-composition controls for S2 and S3 @1000 (CRN keyed on
     (dataset,setting,budget,k,m)), with pos-fixed/neg-fixed for S2.

Does NOT re-run S0-S3 or re-embed. SIMULATED oracle. No paid calls.

Usage: python scripts/run_step3b3_diagnostics.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.data.loaders import load_jigsaw, load_civil_comments, load_20newsgroups  # noqa: E402
from src.embeddings.embedder import BGEEmbedder  # noqa: E402
from src.evaluation.controls import matched_composition_analysis  # noqa: E402
from src.evaluation.metrics import evaluate_predictions  # noqa: E402
from src.evaluation.prevalence_ap import prevalence_adjusted_ap  # noqa: E402
from src.experiment import step3a as S3A  # noqa: E402
from src.experiment.gold_store import GoldLabelStore  # noqa: E402
from src.models.proxy import LogisticRegressionProxy, SingleClassError  # noqa: E402
from src.utils.provenance import crn_seed  # noqa: E402

LOADERS = {
    "jigsaw": lambda: load_jigsaw(target="threat", source="hf", conflict_policy="drop_conflicts"),
    "civil": lambda: load_civil_comments(n_subsample=120000, subsample_seed=0, split_seed=0,
                                         test_frac=0.35, pool_target_prevalence=0.003, thinning_seed=0),
    "20ng": lambda: load_20newsgroups(split_seed=0, test_frac=0.35, pool_target_prevalence=0.01),
}
TARGET_PREV = {"jigsaw": None, "civil": 0.003, "20ng": 0.01}
PROXY = {"class_weight": "balanced", "C": 1.0, "max_iter": 1000}


def feats_for(name):
    b = LOADERS[name]()
    emb = BGEEmbedder(batch_size=64, max_length=256, device="cpu")
    f, _ = S3A.embed_bundle(b, emb, ROOT / ".cache_embeddings")
    return b, f


def near_duplicate_sensitivity(name="jigsaw", thresh=0.99):
    b, f = feats_for(name)
    # normalized rows -> cosine = dot. Find, per test row, max sim to any pool row.
    Xp = f.X_pool.astype(np.float32); Xt = f.X_test.astype(np.float32)
    Xp /= (np.linalg.norm(Xp, axis=1, keepdims=True) + 1e-12)
    Xt /= (np.linalg.norm(Xt, axis=1, keepdims=True) + 1e-12)
    maxsim = np.empty(Xt.shape[0], dtype=np.float32)
    step = 2000
    for i in range(0, Xt.shape[0], step):
        sims = Xt[i:i+step] @ Xp.T  # (chunk, n_pool)
        maxsim[i:i+step] = sims.max(axis=1)
    dup_mask = maxsim >= thresh
    y_test = f.y_test
    report = {
        "dataset": name, "threshold": thresh,
        "n_test": int(len(y_test)),
        "n_near_dup": int(dup_mask.sum()),
        "near_dup_fraction": float(dup_mask.mean()),
        "near_dup_positive_prevalence": float(y_test[dup_mask].mean()) if dup_mask.any() else 0.0,
        "test_positive_prevalence": float(y_test.mean()),
    }
    # Recompute S2 q3 @1000 AP with vs without near-dups (retrain on its acquired set)
    hist = json.load(open(ROOT / f"results/step3b_study_{name}/acquisition_histories.json"))
    s2q3 = next((r for r in hist["S2"] if r["query_id"] in ("q3_direct", "q3_attack", "q3_fan")), None)
    if s2q3:
        ids = s2q3["acquired_ids"][:1000]; labs = np.array(s2q3["acquired_labels"][:1000])
        idx = {rid: k for k, rid in enumerate(f.pool_ids)}
        X = f.X_pool[[idx[i] for i in ids]]
        if len(set(labs.tolist())) == 2:
            proxy = LogisticRegressionProxy(**PROXY, seed=0); proxy.fit(X, labs)
            proba = proxy.predict_proba_positive(f.X_test)
            full = evaluate_predictions(y_test, proba).average_precision
            keep = ~dup_mask
            filt = evaluate_predictions(y_test[keep], proba[keep]).average_precision if y_test[keep].sum() > 0 else None
            report["s2q3_ap_full_test"] = float(full)
            report["s2q3_ap_excluding_near_dups"] = None if filt is None else float(filt)
    return report


def subtype_coverage(name="20ng"):
    b, _ = feats_for(name)
    subtype_map = b.meta.get("subtype_of_id", {})
    all_subtypes = set(b.meta.get("positive_subclasses", []))
    hist = json.load(open(ROOT / f"results/step3b_study_{name}/acquisition_histories.json"))
    out = {"positive_subclasses": sorted(all_subtypes), "by_method": {}}
    def cover(ids, labs):
        pos_ids = [i for i, y in zip(ids, labs) if y == 1]
        seen = {subtype_map.get(i) for i in pos_ids if i in subtype_map}
        seen.discard(None)
        return {"n_positive": len(pos_ids), "subtypes_covered": sorted(seen),
                "coverage": len(seen) / len(all_subtypes) if all_subtypes else 0.0}
    for fam in ("S2", "S3"):
        for r in hist[fam]:
            if r.get("budget") not in (None, 1000):
                continue
            ids = r["acquired_ids"][:1000]; labs = r["acquired_labels"][:1000]
            key = f"{fam}_{r.get('query_id')}_{r.get('seed')}"
            out["by_method"][key] = cover(ids, labs)
    return out


def full_pool_reference(name):
    b, f = feats_for(name)
    tgt = TARGET_PREV[name]
    res = {}
    for C in (0.25, 1.0, 4.0):
        proxy = LogisticRegressionProxy(class_weight="balanced", C=C, max_iter=1000, seed=0)
        try:
            proxy.fit(f.X_pool, f.y_pool)
            proba = proxy.predict_proba_positive(f.X_test)
            ap = evaluate_predictions(f.y_test, proba).average_precision
            padj = prevalence_adjusted_ap(f.y_test, proba, tgt) if tgt is not None else None
            res[f"C={C}"] = {"ap": float(ap), "prevalence_adjusted_ap": None if padj is None else float(padj)}
        except SingleClassError:
            res[f"C={C}"] = {"status": "single_class_failure"}
    return {"dataset": name, "note": "full-pool LR REFERENCE (not an absolute ceiling)",
            "regularization_sensitivity": res}


def matched_controls(name, n_draws=200, budget=1000):
    """Matched-composition for ALL S2 variants + ALL 10 S3 seeds @`budget`.

    P0.2 metric parity: the actual sampler AND all control models use the SAME
    metric_fn (prevalence-adjusted AP for Civil/20NG, ordinary AP for Jigsaw).
    P0.3 reproducibility: CRN seed = SHA-256 of (dataset,setting,budget,k,m),
    NOT method/acquisition-seed. Raw draw arrays preserved.
    """
    b, f = feats_for(name)
    tgt = TARGET_PREV[name]
    metric_fn = ((lambda y, s: prevalence_adjusted_ap(y, s, tgt)) if tgt is not None
                 else (lambda y, s: evaluate_predictions(y, s).average_precision))
    setting = f"tox_ge_0.5@{tgt}" if name == "civil" else (f"rec4@{tgt}" if name == "20ng" else "threat_natural")
    store = GoldLabelStore.from_bundle(b, budget=len(b.train))
    label_map = store.pool_labels_for_analysis()
    idx = {rid: k for k, rid in enumerate(f.pool_ids)}
    hist = json.load(open(ROOT / f"results/step3b_study_{name}/acquisition_histories.json"))

    def sampler_ap(ids, labs):
        if len(set(labs)) < 2:
            return None
        proxy = LogisticRegressionProxy(**PROXY, seed=0)
        proxy.fit(f.X_pool[[idx[i] for i in ids]], np.array(labs))
        proba = proxy.predict_proba_positive(f.X_test)
        return float(metric_fn(f.y_test, proba))

    def run_one(r, with_diag):
        ids = r["acquired_ids"][:budget]; labs = r["acquired_labels"][:budget]
        pos_ids = [i for i, y in zip(ids, labs) if y == 1]
        neg_ids = [i for i, y in zip(ids, labs) if y == 0]
        k, m = len(pos_ids), len(neg_ids)
        base = {"method": r.get("method"), "query_id": r.get("query_id"),
                "seed": r.get("seed"), "budget": budget, "k_positive": k, "m_negative": m,
                "metric": "prevalence_adjusted_ap" if tgt is not None else "average_precision"}
        if k == 0 or len(set(labs)) < 2:
            base.update({"status": "single_class_failure_no_model",
                         "sampler_percentile": None, "selection_effect": None})
            return base
        s_ap = sampler_ap(ids, labs)
        crn = crn_seed(name, setting, budget, k, m)  # SHA-256-derived (P0.3)
        mc = matched_composition_analysis(
            acquired_ids=ids, pool_ids=f.pool_ids,
            feature_of=lambda i: f.X_pool[idx[i]], label_of=lambda i: label_map[i],
            X_test=f.X_test, y_test=f.y_test, sampler_ap=s_ap,
            n_draws=n_draws, seed=crn, metric_fn=metric_fn,
            sampler_positive_ids=pos_ids, sampler_negative_ids=neg_ids,
            run_s1_diagnostics=with_diag)
        d = mc.as_dict()
        d.update(base)
        d["crn_seed"] = crn
        return d

    out = []
    for r in hist["S2"]:
        out.append(run_one(r, with_diag=True))      # all 3 S2 variants + diagnostics
    for r in hist["S3"]:
        out.append(run_one(r, with_diag=False))     # ALL 10 S3 seeds x 3 variants
    return out


def main():
    out_dir = ROOT / "results/step3b3_diagnostics"; out_dir.mkdir(parents=True, exist_ok=True)
    print("SIMULATED GOLD-LABEL ACQUISITION — NOT LLM LABELING  [3B-3 diagnostics]")

    t = time.perf_counter()
    nd = near_duplicate_sensitivity("jigsaw", 0.99)
    print(f"\n[near-dup jigsaw] {nd}")
    (out_dir / "near_duplicate_jigsaw.json").write_text(json.dumps(nd, indent=2, default=str))

    sc = subtype_coverage("20ng")
    covs = [v["coverage"] for v in sc["by_method"].values()]
    print(f"[20ng subtype coverage] mean={np.mean(covs):.2f} min={np.min(covs):.2f} max={np.max(covs):.2f} "
          f"(of {len(sc['positive_subclasses'])} subclasses)")
    (out_dir / "subtype_coverage_20ng.json").write_text(json.dumps(sc, indent=2, default=str))

    refs = {}
    for name in ("jigsaw", "civil", "20ng"):
        refs[name] = full_pool_reference(name)
        print(f"[full-pool ref {name}] {refs[name]['regularization_sensitivity']}")
    (out_dir / "full_pool_reference.json").write_text(json.dumps(refs, indent=2, default=str))

    mc_all = {}
    mc_raw = {}
    for name in ("jigsaw", "civil", "20ng"):
        print(f"[matched controls {name}] running (200 draws; all S2 + 10 S3 seeds)...", flush=True)
        runs = matched_controls(name, n_draws=200, budget=1000)
        # split raw draw arrays (large) from the summary (small)
        summaries, raws = [], []
        for d in runs:
            raw = {"method": d.get("method"), "query_id": d.get("query_id"), "seed": d.get("seed"),
                   "matched_control_aps": d.pop("matched_control_aps", None)}
            if d.get("diagnostics"):
                raw["pos_fixed_aps"] = d["diagnostics"].pop("pos_fixed_aps", None)
                raw["neg_fixed_aps"] = d["diagnostics"].pop("neg_fixed_aps", None)
            summaries.append(d); raws.append(raw)
        mc_all[name] = summaries; mc_raw[name] = raws
        # print S2 lines
        for d in summaries:
            if d.get("method", "").startswith("S2"):
                diag = d.get("diagnostics") or {}
                print(f"   {name} {d['method']} {d['query_id']}: pct={d.get('sampler_percentile')} "
                      f"sel={_r(d.get('selection_effect'))} "
                      f"posfix={_r(diag.get('pos_fixed_mean'))} negfix={_r(diag.get('neg_fixed_mean'))}")
        # S3 percentile summary (mean over 10 seeds, per variant)
        import collections
        byq = collections.defaultdict(list)
        for d in summaries:
            if d.get("method", "").startswith("S3") and d.get("sampler_percentile") is not None:
                byq[d["query_id"]].append(d["sampler_percentile"])
        for q, pcts in byq.items():
            print(f"   {name} S3 {q}: mean percentile over {len(pcts)} seeds = {np.mean(pcts):.2f}")
    (out_dir / "matched_controls.json").write_text(json.dumps(mc_all, indent=2, default=str))
    (out_dir / "matched_controls_raw_draws.json").write_text(json.dumps(mc_raw, indent=2, default=str))
    print(f"\n[3B-3] done in {time.perf_counter()-t:.0f}s -> {out_dir}")


def _r(x):
    return None if x is None else round(x, 4)


if __name__ == "__main__":
    main()

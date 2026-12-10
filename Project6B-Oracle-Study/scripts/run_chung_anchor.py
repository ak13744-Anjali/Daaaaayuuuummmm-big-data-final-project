#!/usr/bin/env python3
"""Chung-STYLE anchor (P3): natural-prevalence random-labeling baseline on Civil.

NOT a reproduction of Chung et al. Differences (all named in the output):
  - data: Civil Comments subsample (120k) vs Chung's benchmarks;
  - labels: SIMULATED gold-label acquisition (human toxicity>=0.5), NOT a Gemini
    teacher LLM;
  - model: BGE-small-en-v1.5 + LogisticRegression vs Chung's Gecko + LR;
  - prevalence: natural ~8% (NOT thinned) vs Chung's mild-imbalance benchmarks;
  - split/eval: our fixed 65/35 id-split, macro-F1 + AP at threshold 0.5.

Clean train/eval partition: the proxy trains ONLY on acquired POOL rows and is
evaluated ONLY on the disjoint held-out test (no row used for both). Kept
analytically SEPARATE from the primary S2/S3 three-dataset study; does not touch
their frozen thinned splits/metrics.

Random labeling budgets: 200, 500, 1000, x 5 seeds. SIMULATED oracle; no paid calls.

Usage: python scripts/run_chung_anchor.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.data.loaders import load_civil_comments  # noqa: E402
from src.embeddings.embedder import BGEEmbedder  # noqa: E402
from src.evaluation.aggregate import aggregate_runs  # noqa: E402
from src.evaluation.metrics import evaluate_predictions, macro_f1  # noqa: E402
from src.experiment import step3a as S3A  # noqa: E402
from src.experiment.step3b import run_simple_trajectory  # noqa: E402
from src.sampling.random_sampler import RandomSampler  # noqa: E402
from src.utils.provenance import git_provenance  # noqa: E402
from src.utils.seeds import set_global_seed  # noqa: E402

BUDGETS = [200, 500, 1000]
SEEDS = list(range(5))
PROXY = {"class_weight": "balanced", "C": 1.0, "max_iter": 1000}


def main():
    out_dir = ROOT / "results/chung_anchor_civil"; out_dir.mkdir(parents=True, exist_ok=True)
    bundle = load_civil_comments(n_subsample=120000, subsample_seed=0, split_seed=0,
                                 test_frac=0.35, pool_target_prevalence=None)  # NATURAL prev
    dist = bundle.distribution()
    print("SIMULATED GOLD-LABEL ACQUISITION — NOT LLM LABELING  [Chung-STYLE anchor]")
    print(f"natural-prev: pool={dist['train']['n']} (prev {dist['train']['prevalence']:.4f}) "
          f"test={dist['test']['n']} (prev {dist['test']['prevalence']:.4f}) fp={bundle.meta['split_fingerprint']}")

    emb = BGEEmbedder(batch_size=64, max_length=256, device="cpu")
    feats, etime = S3A.embed_bundle(bundle, emb, ROOT / ".cache_embeddings")
    print(f"embeddings (cache): {etime}")

    runs = []
    t0 = time.perf_counter()
    for seed in SEEDS:
        for b in BUDGETS:
            set_global_seed(seed)
            r = run_simple_trajectory(bundle, feats, lambda seed=seed: RandomSampler(seed=seed),
                                      budget=b, proxy_cfg=PROXY, target_prevalence=None,
                                      method="chung_style_random", extra={"seed": seed})
            # add macro-F1 at threshold 0.5 (clean train/eval: scores are on test)
            if r.get("test_scores") is not None:
                y_pred = (np.array(r["test_scores"]) >= 0.5).astype(int)
                r["macro_f1"] = macro_f1(feats.y_test, y_pred)
            else:
                r["macro_f1"] = None
            r.pop("test_scores", None); r.pop("acquired_ids", None); r.pop("acquired_labels", None)
            runs.append(r)
    rt = time.perf_counter() - t0

    agg = {}
    tp = dist["test"]["prevalence"]
    for b in BUDGETS:
        aps = [r["average_precision"] for r in runs if r["budget"] == b]
        f1s = [r["macro_f1"] for r in runs if r["budget"] == b and r["macro_f1"] is not None]
        a = aggregate_runs(aps, fallback_ap=tp).as_dict()
        a["macro_f1_mean"] = float(np.mean(f1s)) if f1s else None
        a["macro_f1_std"] = float(np.std(f1s)) if f1s else None
        a["positives_mean"] = float(np.mean([r["positives_found"] for r in runs if r["budget"] == b]))
        agg[b] = a

    summary = {
        "oracle": "SIMULATED GOLD-LABEL ACQUISITION — NOT LLM LABELING",
        "anchor": "Chung-STYLE (NOT a reproduction)",
        "differences_from_chung": [
            "data=Civil Comments subsample (not Chung benchmarks)",
            "labels=simulated human toxicity>=0.5 (not a Gemini teacher LLM)",
            "model=BGE-small + LogisticRegression (not Gecko)",
            "prevalence=natural ~8% (not Chung's mild-imbalance sets)",
            "split/eval=our fixed 65/35 id-split; macro-F1 + AP @0.5",
        ],
        "provenance": {"git": git_provenance()},
        "dataset_meta": bundle.meta, "distribution": dist,
        "embedding": {**feats.embed_meta, **etime},
        "budgets": BUDGETS, "seeds": len(SEEDS),
        "aggregate_by_budget": agg, "runs": runs, "run_time_s": rt,
        "separation_note": "analytically separate from the primary S2/S3 study; "
                           "does not alter its frozen thinned splits/metrics",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    print(f"\n{'budget':>7}{'posμ':>7}{'macroF1':>9}{'AP':>8}{'fail%':>7}")
    for b in BUDGETS:
        a = agg[b]
        print(f"{b:>7}{a['positives_mean']:>7.1f}"
              f"{(a['macro_f1_mean'] or float('nan')):>9.3f}"
              f"{(a['conditional_ap_mean'] or float('nan')):>8.3f}{100*a['failure_rate']:>7.0f}")
    print(f"\nChung-STYLE anchor done in {rt:.0f}s -> {out_dir/'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

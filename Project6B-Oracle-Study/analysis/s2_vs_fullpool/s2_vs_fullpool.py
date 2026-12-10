#!/usr/bin/env python3
"""Offline, read-only check of the 'S2 AP exceeds the full-pool LR reference' observation (Jigsaw).

Uses ONLY committed artifacts + the verified embedding cache; makes no provider/model-labeling call; writes only to its own folder.
  1. exact id checks: S2 acquired ids subset of pool, disjoint from test, no duplicates
  2. exact-text and embedding near-duplicate overlap between acquired items and test rows
  3. recomputes S2 (1000 labels) and full-pool LR (C=1) AP with the SAME proxy/metric code as the study,
     and checks the numbers equal the committed ones
  4. paired test-set bootstrap CI of AP(S2) - AP(full pool) with the repository's frozen paired bootstrap
     (stratified shared test resamples, 2000, seed 0), plus a version excluding near-duplicate test rows
Run from the repository root (needs HF_HUB_OFFLINE=1 with the cached dataset):
    HF_HUB_OFFLINE=1 .venv/bin/python analysis/s2_vs_fullpool/s2_vs_fullpool.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.loaders import load_jigsaw  # noqa: E402
from src.embeddings.embedder import BGEEmbedder  # noqa: E402
from src.evaluation.bootstrap import two_level_bootstrap_paired  # noqa: E402
from src.evaluation.metrics import evaluate_predictions  # noqa: E402
from src.experiment import step3a as S3A  # noqa: E402
from src.models.proxy import LogisticRegressionProxy  # noqa: E402

OUT = Path(__file__).resolve().parent
hist = json.loads((ROOT / "results/step3b_study_jigsaw/acquisition_histories.json").read_text())
summary = json.loads((ROOT / "results/step3b_study_jigsaw/summary.json").read_text())
refjson = json.loads((ROOT / "results/step3b3_diagnostics/full_pool_reference.json").read_text())["jigsaw"]

bundle = load_jigsaw(target="threat", source="hf", conflict_policy="drop_conflicts")
feats, _ = S3A.embed_bundle(bundle, BGEEmbedder(batch_size=64, max_length=256, device="cpu"), ROOT / ".cache_embeddings")
pool_ids, test_ids = list(feats.pool_ids), bundle.test[bundle.id_col].astype(str).tolist()
pool_set, test_set = set(pool_ids), set(test_ids)
assert len(pool_set & test_set) == 0, "pool and test overlap"
pool_text = dict(zip(bundle.train[bundle.id_col].astype(str), bundle.train[bundle.text_col].astype(str)))
test_text = dict(zip(bundle.test[bundle.id_col].astype(str), bundle.test[bundle.text_col].astype(str)))
test_text_set = set(test_text.values())
Xt = feats.X_test.astype(np.float32)
yt = feats.y_test

def ap_of(scores, mask=None):
    y = yt if mask is None else yt[mask]
    s = scores if mask is None else scores[mask]
    return float(evaluate_predictions(y, s).average_precision)

proxy_full = LogisticRegressionProxy(class_weight="balanced", C=1.0, max_iter=1000, seed=0)
proxy_full.fit(feats.X_pool, feats.y_pool)
s_full = proxy_full.predict_proba_positive(Xt)
res = {"n_pool": len(pool_ids), "n_test": len(test_ids), "n_test_pos": int(yt.sum()),
       "pool_test_id_overlap": 0, "full_pool_ap_recomputed": ap_of(s_full),
       "full_pool_ap_committed_C1": refjson["regularization_sensitivity"]["C=1.0"]["ap"], "paraphrases": {}}
res["full_pool_ap_matches_committed"] = abs(res["full_pool_ap_recomputed"] - res["full_pool_ap_committed_C1"]) < 1e-9

for r in hist["S2"]:
    q = r["query_id"]
    ids = [str(i) for i in r["acquired_ids"][:1000]]
    labs = np.array(r["acquired_labels"][:1000], dtype=int)
    idx = [feats.pool_index[i] for i in ids]
    chk = {"n_acquired": len(ids), "n_unique": len(set(ids)), "in_pool": all(i in pool_set for i in ids),
           "intersect_test_ids": len(set(ids) & test_set), "n_positive": int(labs.sum()),
           "gold_matches_pool_labels": bool(np.array_equal(labs, feats.y_pool[idx]))}
    # exact text overlap: acquired item text equal to some test row text
    chk["acquired_text_equal_to_a_test_text"] = int(sum(pool_text[i] in test_text_set for i in ids))
    # embedding near duplicates (cosine >= 0.99) between acquired items and test rows
    Xa = feats.X_pool[idx].astype(np.float32)
    cos = Xa @ Xt.T
    near_test = (cos >= 0.99).any(axis=0)
    chk["n_test_rows_cos_ge_0.99_to_an_acquired_item"] = int(near_test.sum())
    chk["n_acquired_items_cos_ge_0.99_to_a_test_row"] = int((cos >= 0.99).any(axis=1).sum())
    del cos
    proxy = LogisticRegressionProxy(class_weight="balanced", C=1.0, max_iter=1000, seed=0)
    proxy.fit(Xa, labs)
    s2 = proxy.predict_proba_positive(Xt)
    committed = summary["primary_comparison_S3_minus_S2"][q]["1000"]["s2_itt"]
    out = {"checks": chk, "s2_ap_recomputed": ap_of(s2), "s2_ap_committed": committed,
           "s2_ap_matches_committed": abs(ap_of(s2) - committed) < 1e-9,
           "ap_difference_s2_minus_fullpool": ap_of(s2) - res["full_pool_ap_recomputed"]}
    for tag, mask in (("all_test", None), ("excluding_near_dup_test_rows", ~near_test)):
        if mask is not None and mask.sum() == len(mask):
            continue
        y = yt if mask is None else yt[mask]
        if mask is None:
            a, b = {0: s2}, {0: s_full}
            yy = yt
        else:
            a, b = {0: s2[mask]}, {0: s_full[mask]}
            yy = yt[mask]
        bs = two_level_bootstrap_paired(yy, a, b, n_boot=2000, seed=0, name_a="S2", name_b="full_pool_LR")
        out[f"paired_bootstrap_{tag}"] = {"n_test": int(len(yy)), "n_test_pos": int(yy.sum()),
                                          "observed_diff": bs["observed_diff"], "ci95": [bs["ci95_lo"], bs["ci95_hi"]],
                                          "excludes_zero": bs["excludes_zero"], "n_boot_used": bs["n_boot_used"]}
    res["paraphrases"][q] = out

(OUT / "s2_vs_fullpool_results.json").write_text(json.dumps(res, indent=2, sort_keys=True))
print(json.dumps(res, indent=2, sort_keys=True))

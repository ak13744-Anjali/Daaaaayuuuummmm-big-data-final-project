#!/usr/bin/env python3
"""Embed + cache a dataset's pool and test once (recoverable, progress-logged).

Usage:
    python scripts/embed_dataset.py <jigsaw|civil|20ng> [--device cpu] [--n N]

Writes content-addressed cache under .cache_embeddings and a manifest with
measured throughput + length stats. Cache hit short-circuits (recoverable:
pool cache persists even if test embedding is interrupted).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.data.loaders import load_jigsaw, load_civil_comments, load_20newsgroups  # noqa: E402
from src.embeddings.embedder import BGEEmbedder  # noqa: E402
from src.experiment import step3a as S3A  # noqa: E402


def build_bundle(name, n):
    if name == "jigsaw":
        return load_jigsaw(target="threat", source="hf", conflict_policy="drop_conflicts")
    if name == "civil":
        return load_civil_comments(n_subsample=n or 120000, subsample_seed=0, split_seed=0,
                                   test_frac=0.35, pool_target_prevalence=0.003, thinning_seed=0)
    if name == "20ng":
        return load_20newsgroups(split_seed=0, test_frac=0.35, pool_target_prevalence=0.01)
    if name == "civil_natural":
        # Chung-style anchor: NO pool thinning (natural ~8% prevalence).
        return load_civil_comments(n_subsample=n or 120000, subsample_seed=0, split_seed=0,
                                   test_frac=0.35, pool_target_prevalence=None)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["jigsaw", "civil", "20ng", "civil_natural"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    print(f"[embed] {args.dataset} device={args.device} ...", flush=True)
    b = build_bundle(args.dataset, args.n)
    d = b.distribution()
    print(f"[embed] pool={d['train']['n']} test={d['test']['n']} "
          f"fp={b.meta['split_fingerprint']}", flush=True)

    emb = BGEEmbedder(batch_size=args.batch_size, max_length=args.max_length, device=args.device)
    t0 = time.perf_counter()
    feats, timing = S3A.embed_bundle(b, emb, ROOT / ".cache_embeddings")
    total = time.perf_counter() - t0

    lens = np.array([len(t.split()) for t in b.train[b.text_col].astype(str)])
    manifest = {
        "dataset": args.dataset, "embedder": feats.embed_meta, "timing": timing,
        "total_s": total,
        "throughput_rows_per_s": (timing["pool_rows"] + timing["test_rows"]) / total if total else None,
        "pool_shape": list(feats.X_pool.shape), "test_shape": list(feats.X_test.shape),
        "length_stats": {"words_mean": float(lens.mean()),
                         "words_p95": float(np.percentile(lens, 95)),
                         "words_max": int(lens.max()), "max_length_tokens": args.max_length},
        "split_fingerprint": b.meta["split_fingerprint"],
        "dataset_manifest": b.meta["dataset_manifest"],
    }
    out = ROOT / ".cache_embeddings" / f"manifest_{args.dataset}.json"
    out.write_text(json.dumps(manifest, indent=2, default=str))
    print(f"[embed] DONE total={total:.1f}s "
          f"throughput={manifest['throughput_rows_per_s']:.1f} rows/s -> {out}", flush=True)


if __name__ == "__main__":
    main()

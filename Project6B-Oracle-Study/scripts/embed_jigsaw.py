#!/usr/bin/env python3
"""Embed + cache the full Jigsaw `threat` pool and test once (Step 3A Part 3).

Run in the background; writes the content-addressed cache under .cache_embeddings
and an embedding manifest. Records measured wall-clock, throughput, and
text-length/truncation stats. Safe to re-run (cache hit short-circuits).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.data.loaders import load_jigsaw  # noqa: E402
from src.embeddings.embedder import BGEEmbedder  # noqa: E402
from src.experiment import step3a as S  # noqa: E402


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("target", nargs="?", default="threat")
    ap.add_argument("--device", default=None, help="cpu|mps|cuda (default auto)")
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()
    target = args.target
    print(f"[embed] loading jigsaw {target} device={args.device} "
          f"max_length={args.max_length} ...", flush=True)
    b = load_jigsaw(target=target, source="hf", conflict_policy="drop_conflicts")
    d = b.distribution()
    print(f"[embed] pool={d['train']['n']} test={d['test']['n']} "
          f"split_fp={b.meta['split_fingerprint']} dedup={b.meta['dedup_report']['n_removed']}",
          flush=True)

    emb = BGEEmbedder(batch_size=args.batch_size, max_length=args.max_length,
                      device=args.device)
    t0 = time.perf_counter()
    feats, timing = S.embed_bundle(b, emb, ROOT / ".cache_embeddings")
    total = time.perf_counter() - t0

    lens = np.array([len(t.split()) for t in b.train[b.text_col].astype(str)])
    manifest = {
        "target": target,
        "embedder": feats.embed_meta,
        "timing": timing,
        "total_s": total,
        "throughput_rows_per_s": (timing["pool_rows"] + timing["test_rows"]) / total,
        "pool_shape": list(feats.X_pool.shape),
        "test_shape": list(feats.X_test.shape),
        "length_stats": {
            "words_mean": float(lens.mean()),
            "words_p95": float(np.percentile(lens, 95)),
            "words_max": int(lens.max()),
            "max_length_tokens": 256,
        },
        "split_fingerprint": b.meta["split_fingerprint"],
        "dataset_manifest": b.meta["dataset_manifest"],
    }
    out = ROOT / ".cache_embeddings" / f"manifest_{target}.json"
    out.write_text(json.dumps(manifest, indent=2, default=str))
    print(f"[embed] DONE total={total:.1f}s "
          f"throughput={manifest['throughput_rows_per_s']:.1f} rows/s", flush=True)
    print(f"[embed] manifest -> {out}", flush=True)


if __name__ == "__main__":
    main()

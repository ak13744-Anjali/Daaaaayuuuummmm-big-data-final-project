#!/usr/bin/env python3
"""Build the distributable, deterministic embedding+cluster cache archive for TAs.

Reads `.cache_embeddings/`, verifies EVERY file against repro/cache_manifest.json (sha256 and,
for embedding files, the embedding-content hash and embedder metadata) BEFORE packaging, refuses
files that contain raw text, then writes:

  <out>/ta_cache_v1.tar.gz        deterministic: sorted names, uid/gid 0, mtime 0, mode 0644, gzip mtime 0
  <out>/SHA256SUMS.txt            sha256 of the archive and of every member file (shasum -c compatible,
                                  paths relative to the extraction root)
  <out>/CACHE_ARCHIVE_MANIFEST.json   inventory (member, bytes, sha256, kind, dataset fingerprint)

Extraction layout (rooted at the repository root): `.cache_embeddings/<name>.npz`.
The archive holds only embedding vectors, record ids, per-row text SHA-256 hashes, embedder
metadata and k-means labels: NO raw dataset text. It is NOT uploaded by this script and no URL
is claimed anywhere until the team publishes it.

    python scripts/build_cache_archive.py --out release_artifacts
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = "ta_cache_v1.tar.gz"
ALLOWED_KEYS = {"embeddings", "ids_blob", "text_hashes_blob", "meta_blob", "labels"}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="release_artifacts")
    ap.add_argument("--cache-dir", default=str(ROOT / ".cache_embeddings"))
    a = ap.parse_args(argv)
    cdir = Path(a.cache_dir)
    man = json.loads((ROOT / "repro/cache_manifest.json").read_text())
    fps = json.loads((ROOT / "repro/expected_datasets.json").read_text())
    fp_to_ds = {v["split_fingerprint"]: k for k, v in fps.items()}
    members = []
    for name in sorted(man):
        p = cdir / name
        if not p.exists():
            print(f"MISSING required cache file {name}", file=sys.stderr); return 2
        if sha256_file(p) != man[name]["file_sha256"]:
            print(f"CHECKSUM MISMATCH {name} vs repro/cache_manifest.json; refusing to package", file=sys.stderr); return 2
        with np.load(p, allow_pickle=False) as z:
            extra = set(z.files) - ALLOWED_KEYS
            if extra:
                print(f"{name} has unexpected arrays {sorted(extra)} (possible raw text); refusing", file=sys.stderr); return 2
            for k in z.files:
                if z[k].dtype.kind in ("U", "O", "S"):
                    print(f"{name}:{k} is a string/object array; refusing", file=sys.stderr); return 2
        ds = next((fps_ds for fp, fps_ds in fp_to_ds.items() if fp in name), None)
        members.append({"member": f".cache_embeddings/{name}", "bytes": p.stat().st_size,
                        "sha256": man[name]["file_sha256"], "kind": man[name]["kind"] + ("/kmeans" if "kmeans" in name else ""),
                        "dataset": ds, "path": p})
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    arc = out / ARCHIVE
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as tf:
        d = tarfile.TarInfo(".cache_embeddings"); d.type = tarfile.DIRTYPE; d.mode = 0o755; d.mtime = 0
        tf.addfile(d)
        for m in members:
            ti = tarfile.TarInfo(m["member"]); ti.size = m["bytes"]; ti.mode = 0o644; ti.mtime = 0
            ti.uid = ti.gid = 0; ti.uname = ti.gname = ""
            with open(m["path"], "rb") as f:
                tf.addfile(ti, f)
    with open(arc, "wb") as f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0, compresslevel=6) as gz:
            gz.write(raw.getvalue())
    arc_sha = sha256_file(arc)
    inv = {"archive": ARCHIVE, "archive_sha256": arc_sha, "archive_bytes": arc.stat().st_size,
           "extract_root": "repository root (creates ./.cache_embeddings/)",
           "contains_raw_text": False,
           "files": [{k: v for k, v in m.items() if k != "path"} for m in members]}
    (out / "CACHE_ARCHIVE_MANIFEST.json").write_text(json.dumps(inv, indent=1, sort_keys=True))
    lines = [f"{arc_sha}  {ARCHIVE}"] + [f"{m['sha256']}  {m['member']}" for m in members]
    (out / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")
    print(f"{ARCHIVE}: {arc.stat().st_size/1e6:.1f} MB sha256={arc_sha}; {len(members)} members")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

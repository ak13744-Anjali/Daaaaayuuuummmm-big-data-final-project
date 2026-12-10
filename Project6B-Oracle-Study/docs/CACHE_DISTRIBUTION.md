# Embedding and cluster cache (`ta_cache_v1.tar.gz`)

The archive is about 640 MB and is hosted outside the repository; `REPRODUCE.md` section 4 gives the download location.

## Contents

15 files (`repro/release/CACHE_ARCHIVE_MANIFEST.json`): pool and test embeddings for Jigsaw, Civil (thinned and
natural prevalence), 20 Newsgroups and CUAD, and every k-means partition (`*__kmeans50__*.npz`). The Civil
partition is required to reproduce the committed Civil FAST-LTS numbers. Each embedding file holds float32 vectors
(384 d), record ids, per-row text SHA-256 hashes and the embedder metadata (`BAAI/bge-small-en-v1.5` @ `5c38ec7c...`,
CLS pooling, max 256 tokens, normalised). It holds no raw text: `scripts/build_cache_archive.py` verifies every file
against `repro/cache_manifest.json` and refuses string or object arrays.

The archive is deterministic (sorted members, fixed owner, mode and time stamps). Building it twice gave the same
sha256, `74ad00b701e9987f819913992e2c73e654d7770dc2ca92de867eca934b5e99dd`, which is the first line of
`repro/release/SHA256SUMS.txt` together with the sha256 of each member.

## Download, extract, verify

```bash
curl -L -o ta_cache_v1.tar.gz "<ARCHIVE-URL>"
shasum -a 256 ta_cache_v1.tar.gz                 # equals the first line of repro/release/SHA256SUMS.txt
tar -xzf ta_cache_v1.tar.gz                      # in the project folder; creates ./.cache_embeddings/
grep -v ta_cache_v1.tar.gz repro/release/SHA256SUMS.txt | shasum -a 256 -c -
.venv/bin/python scripts/repro.py cache --include-kmeans         # 25 checks
.venv/bin/python scripts/repro.py embed-check --dataset 20ng --n 64   # optional: re-embed 64 rows per split
```

A cache that fails a check must not be used; regenerate it cold (`docs/TA_REPRODUCIBILITY.md` section 4.1). A cache is not
reproducibility evidence by itself. The evidence is the manifest, the recipe, and the cold regeneration of the 20NG and
CUAD caches, which matched these checksums. The Jigsaw and Civil files were not cold-regenerated.

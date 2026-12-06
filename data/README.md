# Data

## In this repo

| File | What it is |
|---|---|
| `cuad_clause.json` | The CUAD clause used as the CUAD predicate (Non-Compete) and its definition |
| `embeddings/scifact/scifact_claims_bge_1.5.npy` | BGE embeddings of SciFact claims |

| `embeddings/scifact/scifact_corpus_bge_1.5.npy` | BGE embeddings of the SciFact abstract corpus |

## Kept in the team Google Drive (not in git)

These are rebuildable: the parquet files come from the public datasets, and the embeddings come from
`notebooks/embeddings/*.ipynb`. Sizes are approximate.

Built study inputs (Drive `p6/data/`, put them in `data/` locally; `.gitignore` already ignores them):

| File | Size | Why it's not in git |
|---|---|---|
| `civil.npy` | 1.4 GB | over GitHub's 100 MB limit |
| `civil.parquet` | 376 MB | over GitHub's 100 MB limit |
| `scifact_cluster.npy` | 170 MB | over GitHub's 100 MB limit |
| `jigsaw.npy` | 123 MB | over GitHub's 100 MB limit |
| `scifact.parquet` | 97 MB | near the limit, rebuildable |
| `scifact.npy` | 85 MB | near the limit, rebuildable |
| `jigsaw.parquet` | 45 MB | over the 10 MB Drive export cap, add by hand if wanted |
| `cuad.npy` | 17 MB | over the 10 MB Drive export cap, add by hand if wanted |
| `cuad.parquet` | 13 MB | over the 10 MB Drive export cap, add by hand if wanted |

Raw embeddings (Drive `pipeline/p6/embeddings/`). No parquet files are kept in git, including the SciFact metadata
(`scifact_claims_meta_1.5.parquet`, 0.4 MB, and `scifact_corpus_meta_1.5.parquet`, 4 MB):

| File | Size | Why it's not in git |
|---|---|---|
| `Civil Comments embeddings/civil_comments_1.5.npy` | 2.8 GB | over GitHub's 100 MB limit |
| `Civil Comments embeddings/civil_comments_1.5.parquet` | 359 MB | over GitHub's 100 MB limit |
| `Jigsaw embeddings/jigsaw_bge_small_1.5.npy` | 245 MB | over GitHub's 100 MB limit |
| `Jigsaw embeddings/jigsaw_meta_1.5.parquet` | 42 MB | over the 10 MB Drive export cap |
| `CUAD embeddings/cuad_train_bge_1.5.npy` | 28 MB | over the 10 MB Drive export cap |
| `CUAD embeddings/cuad_train_meta_1.5.parquet` | 10 MB | over the 10 MB Drive export cap |

Label caches (Drive `p6/`, would go in `results/label_cache/`):

| File | Size | Note |
|---|---|---|
| `labels.sqlite` | 22 MB | cached Gemini teacher labels for the main run; over the Drive export cap, add by hand |
| `labels_inkling.sqlite` | 20 MB | cached Inkling teacher labels; over the Drive export cap, add by hand |

The label caches are under 50 MB, so they can be committed normally if you copy them in.

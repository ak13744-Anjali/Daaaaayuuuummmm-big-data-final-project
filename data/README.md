# Data

All study inputs are built by **Cell 1 of `notebooks/project6_study.ipynb`** from public Hugging Face datasets
(no login needed) and written to the Google Drive folder `MyDrive/p6/data/`. They are rebuildable for $0 in 30–60
minutes on a Colab T4, so only the small ones are in git.

## Cell 1 outputs (Drive `p6/data/`)

Each table has a parquet (id, text, gold label(s), group, test flag) and an `.npy` of fp16, L2-normalized
bge-small-en-v1.5 embeddings (384-d, CLS pooling, max 512 tokens), row-aligned with the parquet.

| File | Rows | What it is | Size | In git? |
|---|---|---|---|---|
| `cuad_clause.json` | | The CUAD clause chosen by the rule (chunk rate 1–5%, ≥ 60 contracts; Non-Compete preferred) and its definition | <1 KB | yes |
| `jigsaw.parquet` / `jigsaw.npy` | 159,571 comments | Jigsaw toxic comments; `gold_toxic` (9.58%) and `gold_threat` (0.30%) | 45 MB / 123 MB | no |
| `civil.parquet` / `civil.npy` | 1,804,874 comments | Civil Comments full train split; gold = toxicity ≥ 0.5 (8.00%) | 376 MB / 1.4 GB | no (over 100 MB) |
| `cuad.parquet` / `cuad.npy` | 22,465 chunks | CUAD contracts cut into 1,500-char chunks, 1,200-char step; gold = a Non-Compete span overlaps (1.42%); grouped by contract | 13 MB / 17 MB | no |
| `scifact.parquet` / `scifact.npy` | 110,900 pairs | Top-100 abstracts per claim for 1,109 claims; gold = pair in MTEB qrels (1.09%); features = claim ⊙ abstract + cosine (385-d); grouped by claim | 97 MB / 85 MB | no |
| `scifact_cluster.npy` | 110,900 | Normalized claim + abstract vectors, used only for LTS clustering on SciFact | 170 MB | no (over 100 MB) |

## Label caches (in git: `results/label_cache/`)

| File | What it is |
|---|---|
| `labels.sqlite` | Every Gemini 3.5 Flash-Lite answer (pilot, main run, yield check) with token counts; the spend ledger |
| `labels_inkling.sqlite` | Every Inkling Small answer (rerun) with token counts; the spend ledger |
| `teacher_compare.sqlite` | Inkling Small and Nemotron 3 Ultra answers on the pilot rows (Cell 7) |

Copy them into `MyDrive/p6/` before rerunning Cells 2–9: every label is then a cache hit and costs nothing.

## Earlier embeddings (not used by the results)

`embeddings/scifact/scifact_claims_bge_1.5.npy` and `scifact_corpus_bge_1.5.npy` come from the earlier embedding
notebooks in `notebooks/embeddings/`, made before the study was rebuilt as one notebook. Cell 1 recomputes all
embeddings itself, and for SciFact it uses the pair features above, so these files are kept only as a record.

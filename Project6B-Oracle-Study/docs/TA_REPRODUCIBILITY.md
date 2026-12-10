# TA reproducibility guide (Project 6B, Direction B)

Audience: a TA with a fresh machine, this repository, and internet access. No API key or provider
account is needed for anything in this guide. Commands run from the project folder.

The logs of the clean-checkout runs (cold 20NG and CUAD v2 regeneration, cache-backed runs) are in
`repro/evidence/clean_checkout/`. The repository does not claim a complete clean-room reproduction;
Section 7 states what each level of check shows.

> **WARNING: the reproduction drivers overwrite results.** `repro/run_all.sh` and every `scripts/run_*.py` /
> `scripts/make_*.py` write into `results/`, `figures/` and `docs/RESULTS_PACKAGE.md` of the checkout they live in, without asking.
> Run them **only in a disposable checkout** (a fresh `git clone`/bundle clone you can delete). `run_all.sh` needs `REPRO_SCRATCH_CLONE=1`
> but that is a self-declaration: it cannot tell a scratch clone from your reference copy. If you overwrote tracked results by mistake,
> `git checkout -- results figures docs` restores them. `scripts/repro.py` itself never writes to `results/` or `figures/`.

Three different things are called "reproduction" in this guide and must not be conflated:

| Level | What it means | Evidence level |
|---|---|---|
| **Exact replay** | the saved inputs (verified embeddings **and the saved k-means partition**, saved histories) are replayed; the committed numbers come back byte-identically | strongest for FAST-LTS; the only route to the committed Civil FAST-LTS numbers |
| **Same-machine regeneration** | recomputation from raw data/embeddings on the same CPU architecture, OS and locked libraries | measured on one M4 machine only |
| **Cold cross-platform reproduction** | a different machine, cold embeddings, refit clustering | **not yet measured**; the tolerance is an allowance, FAST-LTS-dependent claims are reported as PARTITION-SENSITIVITY, never PASS |

The regeneration drivers need a git checkout (they compare against `git show HEAD:<path>`).
`REPRODUCE.md` explains how to make a scratch repository from this folder.

Contents: 1 Environment · 2 Datasets · 3 Rules that prevent overwriting results · 4 Embeddings ·
5 Commands · 6 Teacher experiments (not part of this submission) · 7 Claim index and tolerances · 8 Troubleshooting

---------------------------------------------------------------------------------------------------

## 0. Quick path (about 2 minutes after the pip install; no embeddings, no dataset downloads)

```bash
git clone <this repo> ta && cd ta
python3.13 -m venv .venv                       # the tested interpreter is CPython 3.13.7
.venv/bin/pip install -r requirements.lock.txt # exact, verified lock (about 35 s on a fast line)
.venv/bin/python scripts/repro.py env          # expect: 18 passed, 0 failed
.venv/bin/python scripts/repro.py inputs       # expect: 67 passed (query configs, protocol, every committed result)
.venv/bin/python scripts/repro.py claims       # expect: 26 passed (2,558 leaf checks against saved artifacts)
```

This quick path checks that the committed artifacts are intact and internally consistent with the
claim index. It does **not** re-derive any number. Re-derivation is Sections 4 and 5.

---------------------------------------------------------------------------------------------------

## 1. Environment

| Item | Tested value | Notes |
|---|---|---|
| Python | CPython **3.13.7** (python.org framework build) | 3.13.x expected to work; other minors untested. `scripts/repro.py env` fails on a non-3.13 interpreter. |
| OS / CPU | macOS 15.3 arm64, Apple M4, 10 cores, 16 GiB RAM | Only platform tested. Linux x86_64 and Windows are **untested**. |
| Accelerator | none used. All embeddings are computed with `device="cpu"` | MPS exists on the dev machine but is never selected. A GPU is not required. |
| Dependencies | `requirements.lock.txt` (exact; 103 pins) | Verified: installing it into a fresh venv created without `--system-site-packages` reproduces `pip freeze` line for line. |
| Key pins | numpy 2.3.3, scipy 1.18.1, scikit-learn 1.9.1, pandas 3.1.1, torch 2.8.0, transformers 4.56.1, tokenizers 0.22.0, datasets 2.21.0, huggingface_hub 0.36.2, matplotlib 3.11.2, google-genai 1.75.0 | `datasets>=3` pulls `huggingface_hub>=1` which breaks `transformers 4.56.1`; do not upgrade. |
| Disk | about 1.5 GB of embeddings + 0.4 GB raw data + about 0.5 GB model/dataset downloads | |
| RAM | 16 GiB recommended | Measured peak resident set: 0.98 GB (20NG end-to-end), 0.94 GB (CUAD v2), 1.6 GB (Civil study + evaluation), 2.5 GB (20NG + Jigsaw + Civil + diagnostics in one process tree). |

Do not use `requirements.txt` for reproduction. It is a loose, human-readable list; `requirements.lock.txt` is
authoritative. Create the environment without `--system-site-packages`.

Always set `export TOKENIZERS_PARALLELISM=false`. For a hermetic run also point
`export HF_HOME=$PWD/.hf_home` so no cached model or dataset from a previous project is reused.

**Linux/x86_64 note (untested).** The default PyPI `torch==2.8.0` wheel on Linux is a CUDA build
(about 2 GB). Install the CPU build first:
`pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu`, then the lock. Expect
floating-point differences in the last digits there; use the cross-platform tier in Section 7.

**Expected setup output.**
`scripts/repro.py env` prints `[PASS]` for Python 3.13.x, virtualenv, 14 key pins, torch CPU build,
RAM >= 8 GiB and ends with `SUMMARY: 18 passed, 0 failed`.
The test suite (`pytest tests -q`) needs no embedding cache. The expected result is in `REPRODUCE.md` section 3.
The one expected skip is the opt-in tokenizer check in `tests/test_cuad_passages.py`.

---------------------------------------------------------------------------------------------------

## 2. Datasets

All splits are deterministic. Every dataset's expected size, positive count, split fingerprint and
SHA-256 of ids/texts/labels is stored in `repro/expected_datasets.json`; `scripts/repro.py inputs --dataset D`
loads the dataset exactly as the runners do and asserts all of them. **Run it before any experiment.**

| Dataset | Source and pin | Filter / preprocessing | Split (seeds) | Pool N (pos) | Test N (pos) |
|---|---|---|---|---|---|
| Jigsaw Toxic Comments, `threat` | HF `tasksource/jigsaw_toxicity` @ `d72c9a21492fe5db98cebb029f4fb0ec20e78e30` (159,571 raw rows) | exact-duplicate text dedup; 6 text groups with conflicting labels dropped (12 rows); 159,307 rows remain; positive = `threat==1`; natural prevalence, no thinning | stratified 65/35, `split_seed=0` | 103,550 (306) | 55,757 (164) |
| Civil Comments, `toxicity>=0.5` | HF `google/civil_comments` @ `f2970eb3a55777454c94069077cc8d9b5866312d` (CC0) | random subsample of 120,000 rows (`subsample_seed=0`); dedup + conflict drop leaves 119,445; pool thinned to 0.3% positives with `thinning_seed=0` | `split_seed=0`, `test_frac=0.35` | 71,653 (215) | 41,806 (3,339) |
| Civil Comments, natural pool (Chung-style anchor only) | same | same, **no thinning** | same | 77,639 (6,201) | 41,806 (3,339) |
| 20 Newsgroups (`rec.*` positive) | `sklearn.datasets.fetch_20newsgroups(subset="all", remove=("headers","footers","quotes"))` | drop empty texts; pool thinned to 1% positives | `split_seed=0`, `test_frac=0.35` | 9,467 (95) | 6,388 (1,341) |
| CUAD v1 (competitive-restriction family: Non-Compete, Exclusivity, No-Solicit Of Customers) | Zenodo record 4595826, `CUAD_v1.zip`, SHA-256 `88b694d9...d18e`; extracted `CUAD_v1/CUAD_v1.json` SHA-256 `ed0b77d8...eae` | passages built with the BGE tokenizer (<=256 tokens); positive = passage overlaps an annotated span of any of the 3 kinds | **by contract**, 65/35, `split_seed=0` | 17,121 (384) | 7,977 (218 positive passages) |

Notes:

* The Jigsaw/Civil/20NG preprocessing is fully implemented in `src/data/loaders.py`; nothing has to
  be downloaded by hand. First call downloads from the Hugging Face Hub (about 70 MB Jigsaw, 190 MB
  Civil, 14 MB 20NG via figshare through scikit-learn). Revisions are pinned in code (`HF_JIGSAW_REVISION`,
  `HF_CIVIL_REVISION`).
* Kaggle's original Jigsaw CSV is an alternative source (`data/raw/jigsaw/train.csv`) but was **not**
  used for any result; do not use it for reproduction because its row order and ids differ.
* **MTEB Toxic Conversations is not used.** The Chung replication with an LLM teacher was never run.
* **CUAD (section 2.5).** Obtain the raw file and assert both checksums:

  ```bash
  mkdir -p data/raw/cuad
  curl -sL -o data/raw/cuad/CUAD_v1.zip https://zenodo.org/records/4595826/files/CUAD_v1.zip
  echo '88b694d99007d39777fa44cd72daf8297773d285dc3eab0091ba32078888d18e  data/raw/cuad/CUAD_v1.zip' | shasum -a 256 -c -
  unzip -q -o -d data/raw/cuad data/raw/cuad/CUAD_v1.zip 'CUAD_v1/CUAD_v1.json'
  .venv/bin/python scripts/repro.py inputs --dataset cuad     # asserts the JSON checksum and all counts
  ```

  On Linux use `sha256sum -c` instead of `shasum -a 256 -c`.
  **CUAD v2 only.** The directory `results/cuad/` holds an earlier run that used a wrong kind mapping and
  test-prevalence F1. It carries `results/cuad/INVALID.md` and is **prohibited for any analysis**.
  Do not use it. The claim tooling refuses any
  claim whose artifact path starts with `results/cuad/`. The only valid CUAD outputs are in `results/cuad_v2/`
  (script `scripts/run_cuad_study.py`, which supersedes it). The v2 split fingerprint `066416523bc1759f`
  appears in the embedding cache file names, which is an independent consistency check.
* Input checksums are asserted by `repro.py inputs` (67 repo files + per-dataset content hashes).

---------------------------------------------------------------------------------------------------

## 3. Rules that prevent silently overwriting authoritative results

The experiment scripts write to fixed paths **relative to the checkout they live in**
(`results/step3b_study_*`, `results/fastlts_eval/*`, `results/cuad_v2/*`, `figures/step3b/*`,
`docs/RESULTS_PACKAGE.md`) and overwrite without asking. The committed files under those paths are the
authoritative record. Therefore:

1. **Run every regeneration command only in a scratch repository** (see `REPRODUCE.md` section 0). Never in the
   checkout you are using as the reference. `repro/run_all.sh` enforces this: it refuses to run unless
   `REPRO_SCRATCH_CLONE=1` and refuses if tracked files already differ from `HEAD`.
2. The baseline for comparison is `git show HEAD:<path>` (the committed bytes), never a file you
   regenerated earlier. `scripts/repro.py compare` reads the baseline from git.
3. `scripts/repro.py` itself is read-only with respect to `results/` and `figures/`.
4. Read-only analyses (`repro.py claims`, `make_results_package.py` into a scratch clone) are safe anywhere
   except `make_results_package.py`, which rewrites `docs/RESULTS_PACKAGE.md`.

---------------------------------------------------------------------------------------------------

## 4. Embeddings and caches

**Model (frozen).** `BAAI/bge-small-en-v1.5`, revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` (model
and tokenizer), `max_length=256` tokens (truncation), **CLS pooling**, L2-normalised, `batch_size=64`,
`device="cpu"`, float32, 384 dimensions. Queries are prefixed with
`"Represent this sentence for searching relevant passages: "`; documents have no prefix. Source:
`src/embeddings/embedder.py` (`PINNED_REVISION`, `POOLING`).

**Cache format.** `.cache_embeddings/<dataset_key>__<metadata_fp>.npz` (no pickles). A cache file is
reused only if ordered record ids, per-row text SHA-256 and the embedder metadata all match; otherwise it
is silently recomputed, so a wrong cache cannot be used, only discarded.

There are two reproduction tiers. Do not conflate them.

### 4.1 Full cold reproduction (authoritative; hardware dependent)

Delete or never create `.cache_embeddings/`, then run the pipeline. Embeddings are regenerated from raw
text by `scripts/embed_dataset.py` (or implicitly by any runner).

```bash
.venv/bin/python scripts/embed_dataset.py 20ng     # 15,855 rows, measured 8.6 min (519 s, 30.6 rows/s) in the clean-clone run; 9.3 min in the original run
.venv/bin/python scripts/embed_dataset.py jigsaw   # 159,307 rows, about 86 min on the M4 CPU (30.8 rows/s, from the original run)
.venv/bin/python scripts/embed_dataset.py civil    # 113,459 rows, about 65 min (estimated at 30 rows/s; not independently timed)
.venv/bin/python scripts/embed_dataset.py civil_natural   # only for the Chung-style anchor; another ~119k rows
# CUAD embeds inside scripts/run_cuad_study.py (25,098 passages): measured 882 s (584 s pool + 298 s test); the whole study took 4,999.7 s wall
```

Runtime depends on CPU model and thread count; expect 2-4x slower on a laptop without Apple silicon.
Total cold time for all datasets on the dev machine is about 4 hours. Cold-regenerated end to end during our clean-checkout test: **20 Newsgroups and CUAD**. The regenerated cache files are
byte-identical (same SHA-256) to the ones recorded in `repro/cache_manifest.json`. Jigsaw and Civil were **not** cold-embedded (hours); they were
reproduced only through the verified-cache pathway. See the report.

### 4.2 Faster verified-cache reproduction

You may skip embedding **only** with a cache whose contents match `repro/cache_manifest.json`
(SHA-256 of each `.npz`, SHA-256 of the embedding array bytes, SHA-256 of the id and text-hash blobs, shape, dtype
and full embedder metadata). Verify before use:

```bash
.venv/bin/python scripts/repro.py cache --dataset jigsaw     # also: civil, 20ng, civil_natural, cuad
```

**K-means cluster files are part of the cache.** FAST-LTS clusters the pool embeddings with k-means (50 clusters,
`random_state=0`, `n_init=10`) and caches the labels (`<ds>_<fingerprint>__kmeans50__*.npz`). A fresh refit is **not** guaranteed to give the same
partition: on this machine three refits of the Civil pool (different thread configurations) gave three different partitions, and Civil FAST-LTS numbers then differ from the committed ones
(Section 7, class `cluster_dependent`). Jigsaw and 20NG refits happened to reproduce exactly. Therefore verify the cluster file too:
`python scripts/repro.py cache --dataset civil --include-kmeans` (this is what `run_all.sh --embeddings cache` does).

**Obtaining the cache (ta_cache_v1.tar.gz).** The verified cache is packaged by `scripts/build_cache_archive.py` into a deterministic archive
(sorted members, uid/gid/mtime zeroed; 15 files, about 640 MB; embeddings, record ids, per-row text hashes, embedder metadata and every
k-means file; **no raw dataset text**). Its sha256 and per-file sha256 are in `repro/release/SHA256SUMS.txt` and
`repro/release/CACHE_ARCHIVE_MANIFEST.json` (tracked). The archive is hosted outside the repository (see `docs/CACHE_DISTRIBUTION.md`). With its location in `<ARCHIVE-URL>`:

```bash
# from the repository root of the disposable checkout
curl -L -o ta_cache_v1.tar.gz "<ARCHIVE-URL>"          # or copy it from the shared drive
shasum -a 256 ta_cache_v1.tar.gz        # must equal the first line of repro/release/SHA256SUMS.txt
tar -xzf ta_cache_v1.tar.gz             # creates ./.cache_embeddings/ (deterministic layout)
(cd . && grep -v ta_cache_v1.tar.gz repro/release/SHA256SUMS.txt | shasum -a 256 -c -)   # per-file check
.venv/bin/python scripts/repro.py cache --include-kmeans            # whole manifest: 25 checks
```

**Production of the supplied cache.** It was produced by `scripts/embed_dataset.py <ds>` (and, for CUAD,
`run_cuad_study.py`) on the macOS/M4 machine described above, with the lock in Section 1. The `.npz` files
(about 675 MB) are **not committed to git** (too large, gitignored); they are distributed as the archive above. A cache that fails
verification must not be used; regenerate it cold instead. **A cache sitting in someone's working directory is
not reproducibility evidence by itself**; the evidence is the combination of (manifest + production recipe +
the small cold re-embedding check below).

Independent sanity check that a supplied cache is what the recipe produces (re-embeds a deterministic
64-row subset per split and compares; tolerance 1e-4 absolute, justified in Section 7):

```bash
.venv/bin/python scripts/repro.py embed-check --dataset jigsaw --n 64
```

Which steps need which input:

| Step | Needs embeddings | Needs saved histories |
|---|---|---|
| `run_step3b_study.py D` (re-acquires S0-S3, FAST-LTS) | yes | no |
| `run_fastlts_eval.py D` (CIs, AP, F1_pi, diversity) | yes | `results/step3b_study_D/acquisition_histories.json` (committed) |
| `run_step3b3_diagnostics.py` | yes, all three datasets | committed histories |
| `run_cuad_study.py` | CUAD embeddings (cold or cache) | none; its histories file is gitignored, so v2 is regenerated, not replayed |

---------------------------------------------------------------------------------------------------

## 5. Commands (gold-label simulation; free; no provider calls)

All commands below overwrite files in the checkout they run in. **Run them in a scratch clone (Section 3).**
Seeds and budgets are fixed in code and in the committed configs: budgets 100/250/500/1000; S0 seeds 0-19;
S3 seeds 0-9 per paraphrase; FAST-LTS seeds 0-9; proxy = balanced LogisticRegression (C=1.0, max_iter=1000);
bootstrap `n_boot=2000`, `bootstrap_seed=0`; FAST-LTS uses 50 k-means clusters.

### 5.1 One command

```bash
REPRO_SCRATCH_CLONE=1 bash repro/run_all.sh --datasets "20ng jigsaw civil" --embeddings cold --diagnostics
# faster, with a verified cache in .cache_embeddings/:
REPRO_SCRATCH_CLONE=1 bash repro/run_all.sh --datasets "20ng jigsaw civil" --embeddings cache --diagnostics
# k-means refit instead of the saved cluster file:  add  --tier cold   (FAST-LTS claims become PARTITION-SENSITIVITY reports, never PASS; see Section 7)
# other hardware: add  --tier cross
```

It runs env check, input checksums, dataset assertions, embeddings (cold or verified), study, FAST-LTS
evaluation, optional diagnostics, `make_results_package.py`, regenerates the three `figures/step3b/*_s0_s2_s3.png`
figures (inside the study step), compares every regenerated JSON to the committed baseline, and checks the claim
index at the chosen tolerance tier. It exits non-zero on any failed check.

### 5.2 Individual steps

| What | Command (scratch clone) | Output | Measured/recorded time |
|---|---|---|---|
| S0 random, S1 query top-k, S2 greedy feedback, S3 explore-balanced, FAST-LTS (all budgets, 3 paraphrases) | `python scripts/run_step3b_study.py {jigsaw\|civil\|20ng}` | `results/step3b_study_D/{summary,acquisition_histories}.json`, `figures/step3b/D_s0_s2_s3.png` | recorded in summaries: Jigsaw 447 s, Civil 183 s, 20NG 28 s (cached embeddings, original M4 run) |
| FAST-LTS vs S2/S3 paired bootstrap CIs, AP and prevalence-adjusted F1 (F1_pi), 20NG kind diversity | `python scripts/run_fastlts_eval.py D` | `results/fastlts_eval/D/{metrics,bootstrap}.json`, `coverage_20ng.json` | seconds to minutes |
| Matched-composition and full-pool diagnostics | `python scripts/run_step3b3_diagnostics.py` | `results/step3b3_diagnostics/*.json` | minutes |
| CUAD v2 (confirmatory, preregistered; H2 eligibility) | `python scripts/run_cuad_study.py` | `results/cuad_v2/{summary,bootstrap,coverage}.json` (+ gitignored histories) | 5,017 s recorded in the original run |
| Step 3A random vs query baseline on Jigsaw | `python scripts/run_step3a.py configs/step3a_jigsaw_threat.yaml` then `python scripts/make_figures.py results/step3a_jigsaw_threat` | `results/step3a_jigsaw_threat/*`, `figures/step3a/*` | minutes |
| Chung-style anchor (gold labels, Civil natural pool; **not** a replication) | `python scripts/embed_dataset.py civil_natural` then `python scripts/run_chung_anchor.py` | `results/chung_anchor_civil/summary.json` | about 1 s after embedding |
| Timing (C1-C5 component costs) | `python scripts/run_timing.py D`, `python scripts/run_timing_compare.py D` | `results/fastlts_eval/timings/*.json` | hardware dependent |
| All tables | `python scripts/make_results_package.py` | `docs/RESULTS_PACKAGE.md` | seconds |
| Compare regenerated vs committed | `python scripts/repro.py compare --rtol 1e-9 --atol 1e-9 <files>` | pass/fail per file | seconds |

Prevalence-adjusted metrics: AP and F1 on the 0.3% / 1% thinned pools are evaluated on a test set with higher
natural prevalence, so `F1_pi` and `prevalence_adjusted_ap` reweight to the pool (deployment) prevalence
(`src/evaluation/prevalence_ap.py`). Jigsaw uses plain AP because its pool and test prevalence agree (0.30%).

**Figures.** `run_step3b_study.py` writes `figures/step3b/{jigsaw,civil,20ng}_s0_s2_s3.png`;
`run_step3b1_jigsaw.py` writes `figures/step3b/jigsaw_threat_s2_vs_s3_ap.png` (earlier Jigsaw-only step);
`make_figures.py` writes `figures/step3a/*`. PNG bytes are not compared because they depend on matplotlib,
freetype and platform; the plotted numbers come from the JSON files that **are** compared.
There is no separate figure-only command: each figure is produced by the run that produces its data (the
`run_all.sh` step 5). That is a known limitation.

---------------------------------------------------------------------------------------------------

## 6. Teacher experiments (not part of this submission)

No LLM-teacher experiment was run in this project. Every label in every result is a gold label looked up through
a simulated oracle. Code and plans for a possible teacher arm are not included. The entry `real_teacher_claims`
in `repro/claims.json` records that no real-teacher number exists.

---------------------------------------------------------------------------------------------------
## 7. Claim-to-artifact index and numerical tolerances

`repro/claims.json` (machine readable; generated from the committed artifacts by `repro/make_claims_index.py`,
which also supports `--check`) lists 26 claims with 2,558 leaf checks. Each claim has: `id`, `claim`,
`dataset`, `config`, `seeds`, `artifact`, `command`, `script`, `table_or_figure`, `tolerance_class`, and
`checks` (JSON path + expected value). Run `python scripts/repro.py claims [--tier T] [--only ID]`.

| Claim families | Dataset | Artifact |
|---|---|---|
| `DATA-*` sizes, positives, content fingerprints | jigsaw, civil, 20ng, CUAD v2 | `results/*/summary.json` |
| `S3S2-*` S3 minus S2 ITT AP with paired two-level bootstrap CI, 3 paraphrases x 4 budgets (at budget 1000, 3 of 9 CIs exclude zero, all negative: Jigsaw q1, q2; Civil q3; reproduced exactly) | jigsaw, civil, 20ng | `results/step3b_study_D/summary.json` |
| `S0-*` random baseline success counts, ITT AP | same | same |
| `FASTLTS-*`, `METRICS-*` FAST-LTS minus S2/S3 on AP and F1_pi with CIs; per-seed AP/F1_pi at budget 1000 | same | `results/fastlts_eval/D/{bootstrap,metrics}.json` |
| `DIVERSITY-20ng` kinds covered and rarefaction expectation | 20ng | `results/fastlts_eval/20ng/coverage_20ng.json` |
| `CUAD-v2-eligibility` median S2 F1_pi@1000 = 0.2337 < 0.25 so H2 INELIGIBLE (not tested) | cuad | `results/cuad_v2/summary.json` |
| `MATCHED-*` matched-composition control | jigsaw, civil, 20ng | `results/step3b3_diagnostics/matched_controls.json` |
| `ANCHOR-civil` Chung-style gold-label anchor (not a replication) | civil natural | `results/chung_anchor_civil/summary.json` |
| `TIMING-*` | | presence only, never numeric |

**Tolerance classes** (`repro/claims.json -> tolerance_policy`):

* `exact` (counts, fingerprints, booleans, strings): no floating point involved; any difference is a defect.
* `deterministic_float` (S0, S2, S3, matched controls, anchor): tier `saved` rel 1e-12 (the committed file itself); tier
  `regen_same_platform` rel 1e-9 (same CPU architecture, OS and the locked library versions: **measured byte-identical** for all of
  S0-S3 on 20NG, Jigsaw and Civil); tier `regen_cross_platform` 5e-3 absolute/relative. The cross-platform allowance exists because
  LogisticRegression (lbfgs) coefficients and BLAS reductions differ in low-order bits across CPUs and a top-k
  selection among near-tied scores can flip. It is a conservative engineering allowance,
  **not measured on any second platform**, and no bitwise claim is made anywhere.
* `cluster_dependent` (everything that consumes FAST-LTS: `FASTLTS-*`, `METRICS-*`, `DIVERSITY-20ng`): the **reproduction route is exact replay of the
  saved, checksummed k-means partition**: tiers `saved` (rel 1e-12) and `regen_same_platform` (rel 1e-9) are strict numerical checks (measured byte-identical
  for Civil with the cluster file supplied). When the partition is **refit** (tiers `regen_cold_clusters`, `regen_cross_platform`) there is **no tolerance and no
  PASS**: the checker prints `PARTITION-SENSITIVITY` with the original and refit effect size, 95% CI, sign and excludes-zero flag for every reported comparison
  (`--sensitivity-report FILE` writes the full table), and prints `DIFFERS` (counted as a failure) whenever a sign or an excludes-zero flag changes. Measured on the one
  refit that was run through FAST-LTS (ARI 0.997 against the committed partition): Civil FAST-LTS-minus-S2/S3 differences moved by up to 0.0077 and the
  q2_hostile / budget 500 / vs S2 / AP flag flipped (True to False), which this checker reports as `DIFFERS` (3 comparisons changed sign or flag). The effect of the
  more different partitions (ARI about 0.6) was never evaluated, and **no clustering-robustness claim is made**.
  **All FAST-LTS confidence intervals are conditional on the saved partition**: the paired two-level bootstrap resamples seeds and test items with the partition held fixed,
  so the intervals contain seed and test-set variability but not clustering variability.
* `hardware_dependent` (timings): only presence is checked.
* Embedding check: 1e-4 absolute on float32 unit vectors (observed values in the report); embeddings
  differ across BLAS/torch builds in the 1e-6 range.
* Tier `saved` of the claim check only proves the committed artifacts match the index (they were read
  from the same files); the independent evidence is the regeneration tiers.

---------------------------------------------------------------------------------------------------

## 8. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `repro.py env` FAIL on a pin | You did not install `requirements.lock.txt` into a fresh venv. Recreate the venv without `--system-site-packages`. |
| `ModuleNotFoundError: faiss` | Optional and not used; ignore. |
| `huggingface_hub` / `transformers` import error after `pip install -U` | Do not upgrade; use the lock. |
| HF download 429 / timeout | Retry; the datasets and model are pinned by revision. Set `HF_HOME` to a writable dir. |
| `inputs --dataset cuad` says missing file | Do Section 2 CUAD download first. Never point it at `results/cuad/`. |
| `inputs` split fingerprint mismatch | Library drift (pandas/numpy/datasets) or different source revision. Use the lock; do not "fix" the expected value. |
| `cache` content hash mismatch | The cache does not correspond to this commit's embedder or data; delete and regenerate cold. |
| Civil FAST-LTS numbers differ after a cold run | The k-means partition changed (not bit-reproducible). Reproduce the committed numbers by supplying the verified cluster file (`repro.py cache --include-kmeans`). A refit is reported as PARTITION-SENSITIVITY / DIFFERS (Section 7), never PASS. S0-S3 must still match exactly. |
| Comparison differs at about 1e-3 on other hardware | Expected only under `--tier cross`; check integer fields still match. If integer fields (positives found) differ, report it as a platform divergence, do not widen tolerances. |
| `run_all.sh` refuses to run | Intentional guard (Section 3). |
| Linux: torch downloads a 2 GB CUDA wheel | Use the CPU index URL in Section 1. |
| Out of memory | Reduce nothing in code (would change results); use a machine with >= 16 GiB, or run one dataset at a time. |

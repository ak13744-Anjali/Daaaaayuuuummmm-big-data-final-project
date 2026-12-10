# Reproducing the results

No model-provider API is called by any command here, and no key is needed. Only dataset and model downloads
(Hugging Face, scikit-learn, Zenodo) use the network. Run everything from this folder. Details, tolerance rules and the
claim index are in `docs/TA_REPRODUCIBILITY.md`.

The "Observed" lines were produced by running these commands on a copy of this folder (macOS 15.3 arm64, Apple M4,
16 GiB, CPython 3.13.7) on 2026-12-10.

| Step | Needs | Rewrites `results/`? |
|---|---|---|
| 1 Setup, 2 Saved-artifact checks, 3 Tests | Python, network for `pip` | no |
| 4 Cache archive, 5 S2-versus-full-pool | the archive (about 640 MB), datasets | writes one file in `analysis/` |
| 6 Study regeneration, 7 CUAD v2 | steps 1 and 4, a scratch git repository | **yes** |

## 1. Setup

```bash
python3.13 -m venv .venv                         # without --system-site-packages
.venv/bin/pip install -r requirements.lock.txt   # exact lock
export TOKENIZERS_PARALLELISM=false HF_HOME="$PWD/.hf_home"
```

Observed: `pip freeze` equals the lock. Only Python 3.13 is expected to work. On Linux install the CPU `torch==2.8.0` wheel first
(see the header of the lock file); Linux was not tested.

## 2. Saved-artifact checks

```bash
.venv/bin/python scripts/repro.py env       # Observed: 18 passed, 0 failed
.venv/bin/python scripts/repro.py inputs    # Observed: 67 passed, 0 failed
.venv/bin/python scripts/repro.py claims    # Observed: 26 passed, 0 failed
```

`inputs` hashes the protocol, query configurations and committed results. `claims` checks 26 claims (2,558 comparisons)
against the saved result files. These compare saved files with saved files and do not regenerate anything.

## 3. Tests

```bash
.venv/bin/python -m pytest tests -q -rs     # Observed: 149 passed, 1 skipped (about 2 to 5 minutes)
```

The tests need no cache. The skip is an opt-in tokenizer check in `tests/test_cuad_passages.py`. They cover sampler
isolation (selection cannot read hidden labels), the samplers and FAST-LTS, metrics, bootstrap, diversity, dataset loading
and de-duplication, the embedding cache, and the corrections listed in `tests/test_p0_corrections.py`.

## 4. Embedding cache

`ta_cache_v1.tar.gz` (639,884,785 bytes) is hosted outside the repository: **`<ARCHIVE-URL>`**. It holds embeddings, ids and
hashes for the pool and test sets and the saved k-means partitions, and no raw text (`docs/CACHE_DISTRIBUTION.md`).

```bash
curl -L -o ta_cache_v1.tar.gz "<ARCHIVE-URL>"
shasum -a 256 ta_cache_v1.tar.gz      # 74ad00b701e9987f819913992e2c73e654d7770dc2ca92de867eca934b5e99dd
tar -xzf ta_cache_v1.tar.gz           # creates ./.cache_embeddings/
grep -v ta_cache_v1.tar.gz repro/release/SHA256SUMS.txt | shasum -a 256 -c -       # Observed: 15 OK
.venv/bin/python scripts/repro.py cache --include-kmeans                           # Observed: 25 passed
.venv/bin/python scripts/repro.py embed-check --dataset 20ng --n 64                # Observed: 2 passed
```

## 5. S2 versus the full-pool reference, and the paper figures

```bash
.venv/bin/python analysis/s2_vs_fullpool/s2_vs_fullpool.py   # needs the cache; downloads the Jigsaw dataset
git diff --stat -- analysis                                    # Observed: no change to the saved JSON
```

`python analysis/paper_figures/make_paper_figures.py` redraws the two Track B summary figures (Jigsaw trajectories and the differences
from S2) from the saved results and writes the plotted values to CSV; it needs no cache. The S2 script recomputes the S2 and full-pool AP values, asserts they equal the committed ones, checks that acquired ids
are disjoint from test ids, and writes the paired-bootstrap intervals quoted in the README.

## 6. Regenerating the studies (scratch repository only)

`repro/run_all.sh` and the `scripts/run_*.py` scripts overwrite `results/`, `figures/` and `docs/RESULTS_PACKAGE.md`. The
comparison baseline is `git show HEAD:<file>`, so run them in a throw-away git repository made from this folder (do this
before creating `.venv`, or add it to `.gitignore`):

```bash
cp -R . /tmp/p6b_scratch && cd /tmp/p6b_scratch
git init -q -b scratch && git add -f -A && git -c user.name=scratch -c user.email=scratch@example.invalid commit -q -m baseline
# repeat steps 1 and 4 here, then:
REPRO_SCRATCH_CLONE=1 bash repro/run_all.sh --datasets "20ng jigsaw civil" --embeddings cache --tier same --diagnostics
```

(`git add -f` is needed because `.gitignore` lists the result JSON files.) The script checks the environment and inputs,
rebuilds each dataset, runs `run_step3b_study.py` and `run_fastlts_eval.py`, runs the matched-composition diagnostics,
and compares every regenerated JSON with the committed one (`rtol = atol = 1e-9`; run times, git hashes and similar
volatile fields are ignored). `--embeddings cold` re-embeds from raw text (hours); `--tier cold` refits k-means, in which case
FAST-LTS-dependent claims are reported as partition-sensitive instead of passing.

Observed: exit 0. All 15 regenerated JSON files (S0 to S3 and FAST-LTS summaries, FAST-LTS metrics and bootstrap, acquisition histories,
20NG coverage, matched controls, full-pool reference) compared identical to the committed ones, and the claim check on them reported
`13 passed, 0 failed`. The run took 351 minutes while two other verification jobs shared the machine (about 137 minutes alone).
Afterwards the only differences from the committed files were run times, git hashes and similar volatile fields.

## 7. CUAD v2 (pre-registered study)

```bash
mkdir -p data/raw/cuad
curl -sL -o data/raw/cuad/CUAD_v1.zip https://zenodo.org/records/4595826/files/CUAD_v1.zip
echo '88b694d99007d39777fa44cd72daf8297773d285dc3eab0091ba32078888d18e  data/raw/cuad/CUAD_v1.zip' | shasum -a 256 -c -
unzip -q -o -d data/raw/cuad data/raw/cuad/CUAD_v1.zip 'CUAD_v1/CUAD_v1.json'
.venv/bin/python scripts/repro.py inputs --skip-files --dataset cuad
.venv/bin/python scripts/run_cuad_study.py        # cold: about 83 minutes on the reference machine
.venv/bin/python scripts/repro.py compare --regen-root . --baseline-ref HEAD --rtol 1e-9 --atol 1e-9 \
  results/cuad_v2/summary.json results/cuad_v2/bootstrap.json results/cuad_v2/coverage.json results/cuad_v2/acquisition_histories.json
```

Observed: the run printed `H2 NOT TESTED — INELIGIBLE (median S2 F1_pi@1000 0.2337 < 0.25 at pool prevalence)` and the four compared
files reported `4 passed, 0 failed` (140 minutes with the cache while sharing the machine; 42 minutes when run alone in the earlier verification).

Do not use `results/cuad/`; it is a withdrawn run with wrong labels, and the claim tooling refuses it.

## What these checks do and do not show

Steps 2 and 3 confirm that the saved results are intact and consistent and that the code behaves as tested. Steps 5 to 7
regenerate results from the cached embeddings and compare them with the committed files. Only 20NG and CUAD were
re-embedded from raw text in the original clean-checkout runs (`repro/evidence/clean_checkout/`); Jigsaw and Civil were not.
Only one platform was used. FAST-LTS numbers are reproducible only by replaying the saved k-means partition.

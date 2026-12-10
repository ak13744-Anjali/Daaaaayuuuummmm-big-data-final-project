# Project 6B: Sampling for Rare-Positive Semantic Filters (gold-oracle study)

CS-GY 6513 Big Data, NYU Tandon. Project 6, Track B ("Finding Positives Cheaply").

This repository compares strategies for choosing which rows to label when positives are rare. Labels come from the
datasets' own human annotations, served through a simulated oracle. **No LLM labeler was used. No real LLM labels or
LLM-teacher results were produced by this experimental track.** A separate study with a real LLM teacher is kept elsewhere.
No number here is comparable with a number from that study.

## Research question

A semantic filter such as "this comment contains a threat" can be answered cheaply by a proxy classifier trained on a
small labeled sample. When positives are about 0.3% of the data, a random sample contains almost none. At a fixed
label budget, does finding more positives improve the proxy, or does the choice of which rows to label matter beyond
the count of positives? The study is an empirical comparison; it does not introduce a new algorithm.

## Gold-label oracle

Each sampler asks an oracle for the label of every row it selects, and the oracle returns the stored human label.
Samplers never see labels of unselected rows (`src/sampling/context.py`, `tests/test_isolation.py`). This removes labeler
noise, makes runs free and repeatable, and allows comparison against ground truth. The price is that results describe
sampling strategy under perfect labels. They say nothing about how an LLM labeler's errors would change the ranking.

## Datasets and predicates

| Dataset | Predicate | Pool (positives) | Test |
|---|---|---|---|
| Jigsaw Toxic Comments (`tasksource/jigsaw_toxicity` @ `d72c9a21`) | `threat` | 103,550 (306; 0.30%) | 55,757 (164) |
| Civil Comments (`google/civil_comments` @ `f2970eb3`) | toxicity >= 0.5, pool thinned to 0.3% | 71,653 | 41,806 |
| 20 Newsgroups (scikit-learn) | `rec.*` vs rest, pool thinned to 1% | 9,467 (95) | 6,388 |
| CUAD v1 (Zenodo 4595826) | Non-Compete, Exclusivity, No-Solicit Of Customers | 17,121 (384) | 7,977 |

## Sampling strategies

| ID | Strategy |
|---|---|
| S0 | Uniform random sample |
| S1 | Rows most cosine-similar to the embedded query, taken once |
| S2 | Greedy relevance feedback: seeded by the query, each batch takes the rows the current proxy scores highest |
| S3 | S2 with 6 of every 25 labels drawn uniformly at random (24%) |
| FAST-LTS | Query-seeded k-means (k=50) with a Thompson-sampling bandit over clusters, updated per label, plus the proxy |

FAST-LTS adapts the cluster bandit of Barbosa et al. (SIGMOD 2025) to a logistic-regression proxy; it updates after every
label while S2 and S3 update once per batch of 25.

## Setup

* Embeddings: `BAAI/bge-small-en-v1.5` @ `5c38ec7c`, max length 256, CPU, fp32.
* Proxy: logistic regression, `class_weight=balanced`, `C=1`, `max_iter=1000`, threshold 0.5.
* Budgets: 100, 250, 500, 1000 labels along one anytime trajectory per seed (batches of 25).
  Checked against `scripts/run_step3b_study.py`, `scripts/run_cuad_study.py`, `configs/step3b_jigsaw_threat.yaml` and the saved summaries.
* Seeds: S0 has 20; S3 and FAST-LTS have 10 per paraphrase; S1 and S2 are deterministic. Each query has 3 frozen paraphrases (`configs/queries_*.yaml`).
* Metrics: average precision (AP) on the held-out test split; prevalence-adjusted AP on Civil and 20NG, whose test prevalence
  differs from the pool; F1 at the pool prevalence (F1_pi) for CUAD and FAST-LTS. A seed whose proxy sees one class scores the
  base rate (intention-to-treat).
* Uncertainty: paired two-level bootstrap, 2000 resamples, seed 0 (500 at budgets below 1000 in the FAST-LTS evaluation).

## Principal results (budget 1000)

AP of the best paraphrase; S0 over 20 seeds; S3 mean over 10 seeds. Source: `docs/RESULTS_PACKAGE.md`.

| Dataset | S0 | S1 | S2 | S3 | S2 positives found |
|---|---|---|---|---|---|
| Jigsaw `threat` | 0.141 | 0.290 | 0.423 | 0.417 | 207-223 of 306 |
| Civil (prev.-adjusted) | 0.007 | 0.008 | 0.050 | 0.034 | 10-32 |
| 20NG (prev.-adjusted) | 0.529 | 0.650 | 0.700 | 0.701 | 88 of 95 |

Query-seeded greedy feedback (S2) finds far more positives than random and gives a better proxy on all three.

## Negative and inconclusive findings

* S3 shows no consistent advantage over S2. Of nine S3 minus S2 comparisons, three have intervals excluding zero, all negative
  (Jigsaw q1, q2; Civil q3). The pre-declared consistency criterion is met in neither direction, and this does not show equivalence.
* FAST-LTS is not uniformly better than S2. Its AP is lower on Jigsaw (-0.010 to -0.017; the interval excludes zero for q3) and
  on 20NG (about -0.02, all excluding zero); on Civil it is higher for q2 (+0.0145) and indistinguishable for q1 and q3.
  These runs were fixed before the confirmatory freeze and are exploratory. Intervals are conditional on one saved k-means
  partition; a refit changed one Civil significance flag, so FAST-LTS results are partition-sensitive.
* CUAD hypothesis H2 was not tested. The pre-registered eligibility rule needs median S2 F1_pi >= 0.25 at 1000 labels;
  the measured median is 0.2337, so the test is ineligible. An earlier CUAD run with wrong labels is kept in `results/cuad/` (marked INVALID).
* S2 against the full-pool reference on Jigsaw: a logistic regression on all 103,550 pool labels has AP 0.390. S2 with 1000
  labels is nominally higher (+0.022 to +0.032), but every paired-bootstrap interval includes zero on the full test set
  (`analysis/s2_vs_fullpool/`). Acquired ids do not overlap test ids. Matched-composition controls put S2 about 0.12 AP above
  random draws with the same positive/negative counts. The full-pool model is a reference, not a ceiling.
* Diversity is ceiling-bound: all adaptive methods cover the four 20NG kinds by 250 labels, and S2 covers all three CUAD kinds by 100.

## Installation and reproduction

Python 3.13 (tested with 3.13.7 on macOS arm64). Run commands from this folder. `REPRODUCE.md` has the full procedure and observed output.

```bash
python3.13 -m venv .venv && .venv/bin/pip install -r requirements.lock.txt
export TOKENIZERS_PARALLELISM=false HF_HOME="$PWD/.hf_home"
.venv/bin/python scripts/repro.py env       # environment checks
.venv/bin/python scripts/repro.py inputs    # checksums of configs, protocol and saved results
.venv/bin/python scripts/repro.py claims    # saved results against the claim index
.venv/bin/python -m pytest tests -q         # offline tests
```

These checks compare saved files with saved files. Regeneration (`repro/run_all.sh`, `scripts/run_*.py`) rewrites `results/`
and must be run in a scratch copy; it needs the embedding cache below.

## Repository structure

| Path | Contents |
|---|---|
| `src/` | data loaders, samplers, proxy, metrics, bootstrap, diversity, experiment drivers |
| `scripts/` | experiment entry points, `repro.py`, figure and table generators |
| `configs/` | query paraphrases and run configurations |
| `tests/` | offline tests |
| `results/` | saved results; `archive_2026-11-30` and `step3b_jigsaw_threat_v1_coldstart_deviation` are superseded runs kept for provenance |
| `figures/` | plots generated from the saved results |
| `analysis/` | `s2_vs_fullpool/`: S2 versus full-pool check; `paper_figures/`: script and data for the two summary figures in the paper |
| `repro/` | claim index, input checksums, run driver, cache manifest and evidence logs |
| `docs/` | protocol, pre-registration, results package, reproducibility guide, background notes; `docs/history/` has the project logs |

## External data and limitations

* The embedding cache `ta_cache_v1.tar.gz` (about 640 MB, ids, vectors and hashes only) is hosted outside the repository, sha256
  `74ad00b7...e99dd`. Datasets are downloaded from pinned sources at run time; raw text is not redistributed. Jigsaw and 20NG licence terms were not verified.
* Gold oracle only: labeler noise is not modeled, and conclusions do not transfer to an LLM labeler without a separate study.
* One embedding model, one proxy and four budgets. Jigsaw `threat` carries most of the rare-positive evidence.
* The Jigsaw, Civil and 20NG runs were executed before the pre-registration freeze and are exploratory; only the CUAD study was pre-registered.
* Verified on one machine (Apple M4, macOS 15). Cold re-embedding matched the cache for 20NG and CUAD; Jigsaw and Civil were not
  cold-regenerated, and no second platform was tested. Refit k-means reproduces only within a fixed thread configuration.
* `docs/PROTOCOL.md` describes S3 as 25% exploration; the implementation reserves 6 of 25 labels (24%) and all results use it. See `docs/PROTOCOL_ERRATA.md`.
* `requirements.lock.txt` also lists `google-genai`, which was in the verified environment but is not used by any code here.

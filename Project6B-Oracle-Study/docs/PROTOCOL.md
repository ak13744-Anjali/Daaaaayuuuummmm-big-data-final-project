# PROTOCOL — authoritative experimental specification

**Project:** Proxy Models for Needle-in-a-Haystack Semantic Filters (Track B)
**Team:** Dayummmm · CS-GY 6513 (NYU Tandon) · Deadline 2026-12-09
**Frozen:** Step 2 (2026-11-28). **This document is authoritative.** Where any
other doc conflicts, PROTOCOL wins; conflicts are flagged in the superseded docs.

---

## 1. Primary research question

> At fixed small labeling budgets under extreme class imbalance, does finding
> more positive examples improve the downstream semantic-filter proxy, or does
> the *selection* of which examples are labeled matter independently?

**Contribution claim (bounded):** an empirical investigation. We do **not**
claim that query-guided sampling, cluster bandits, or lightweight proxies are
new. Closely related prior/concurrent work (Chung, LTS, PROBE, OASIS,
AutoTAR/CAL, SEALS, AnchorAL, nonmyopic active search) is cited; see
`LITERATURE_MATRIX.md`.

## 2. Samplers (planned)

| ID | Sampler | Status |
|----|---------|--------|
| S0 | Uniform random | **implemented (Step 2)** |
| S1 | Query-embedding cosine-similarity top-K | planned (Step 3) |
| S2 | Greedy relevance feedback w/ logistic regression (≈ AutoTAR/CAL) | planned |
| S3 | Greedy relevance feedback + 25% reserved random exploration | planned |
| S4 | Query-guided cluster-adaptive hybrid (team proposal) | planned |

**Only S0 is implemented in Step 2.** S1–S4 are specified, not built.

### Label accounting (identical for all samplers)
All labels acquired for training count toward the same budget **B** —
initialization, pilot, query-seed, exploration, and adaptive-acquisition labels
alike. A separately provided validation/calibration set (none in the primary
study) must have its size and supervision cost disclosed. No sampler is called
"more label-efficient" on the basis of extra undisclosed supervision.

### Budgets & trajectories
Checkpoints **B ∈ {100, 250, 500, 1000}**. Prefer **anytime** acquisition: one
uninterrupted trajectory evaluated at the checkpoints. Random (S0) is naturally
nested (single permutation → prefix property, verified).

## 3. Datasets (planned)

| # | Dataset | Role | Status |
|---|---------|------|--------|
| 1 | Jigsaw Toxic Comments (`threat` 0.30%, `identity_hate` 0.88%) | naturally rare positives | **threat run (Step 2)** |
| 2 | Civil Comments (fixed predicate) | controlled prevalence sweep | loader stub |
| 3 | 20 Newsgroups (headers/footers/quotes removed) | positive-subtype diversity | planned |
| 4 | Toxic Conversations | Chung-style anchor (source overlaps Civil Comments) | loader stub |

BEIR **deferred** (incomplete qrels). Main benchmarks use **human gold labels**
via a **simulated oracle** — explicitly distinguished from real LLM labeling.
All query predicates and paraphrases are **frozen before** evaluating
query-guided methods.

## 4. Splitting

One **fixed deterministic** split per dataset: **~65% acquisition pool / ~35%
held-out test**, stratified by label **after dedup**. (Implementation carves a
tiny val slice from the test region only to satisfy the container; it is **not**
used for tuning in the primary study.) No test labels/metrics may influence
method config, sampling, or hyperparameters. Any tuning uses a **separate
development predicate**. One split limits generalization claims — stated as a
limitation.

## 5. Evaluation

- **Primary metric:** held-out **Average Precision (AP)**.
- Secondary diagnostics at **fixed 0.5 threshold**: precision, recall, F1,
  confusion matrix. **F1@0.5 is NOT deployment-optimal** and is not described
  as such.
- **Prevalence-adjusted AP** for controlled sweeps (standardize to a target
  prevalence π; equals ordinary AP when π = eval prevalence; assumes stable
  class-conditional score distributions). Distinguish acquisition-pool /
  test / target-deployment prevalence.
- **Failure handling:** on one-class acquisition record `single_class_failure`;
  do not fabricate predictions; include failures in the **failure rate**; report
  (1) failure rate, (2) **conditional AP** among successes, (3) **intention-to-
  treat (ITT) AP** under a stated fallback (random table ranking, theoretical
  E[AP] ≈ test prevalence — a theoretical reference, not a realized metric, kept
  out of raw model-metric fields).

## 6. Statistics

- **20 acquisition seeds** for stochastic methods where runtime allows.
- Deterministic query methods evaluated over **frozen paraphrases**; three
  paraphrases are NOT treated as a representative random sample of all queries.
- Paired comparisons only when pairing is meaningful. Report uncertainty; no
  unsupported significance claims.

## 7. Matched-composition control (central)

For an acquired sample with k positives and m negatives, build analysis-only
control training sets with the same (k, m) drawn at random from the pool
(≥5 draws), train identical LR proxies, evaluate on the same test set. Report
sampler AP, matched-control AP, uniform-random AP, positive count, and the
**composition-** vs **selection-associated** AP differences. Matched controls
**may** read gold labels (retrospective); they **never** guide acquisition or
tuning. The decomposition is **descriptive, not causal**.

## 8. Reproducibility

Each run records: dataset, predicate/target, source, sampler, embedding model +
pinned revision + pooling + truncation, proxy config, seed, budget, acquired
positive count, failure status, held-out metrics, timings, split fingerprint,
and git revision. Embeddings and cluster assignments are cached (predicate-
independent), keyed by content/metadata fingerprints and aligned to record IDs.

## 9. Integrity

Simulated gold-label oracle results are labeled **"SIMULATED GOLD-LABEL
ACQUISITION — NOT LLM LABELING."** Published results, our measurements,
hypotheses, simulations, and estimates are kept distinct. We do not claim any
adaptive method beats random until measured.

---

## Step 3A addendum (frozen 2026-11-28)

**Goal:** a scientifically valid S0 (random) vs S1 (query top-K) comparison on
identical frozen BGE embeddings. (S2–S4 are Step 3B.)

### Frozen queries
Three paraphrases of the Jigsaw `threat` predicate in
`configs/queries_jigsaw_threat.yaml` (hash recorded in every query result).
BGE query instruction prefix on queries only; comments embedded without a
prefix. Paraphrases reported **separately** as deterministic variants, not as
random seeds.

### Data (pinned)
`tasksource/jigsaw_toxicity` revision `d72c9a21492fe5db98cebb029f4fb0ec20e78e30`
(mirror of the ORIGINAL challenge train split; 159,571 rows; prevalences
verified). Dataset manifest = SHA-256 over ordered ids / texts / labels.
**License caveat:** the mirror's apache-2.0 tag does NOT override the original
Jigsaw/Kaggle terms.

### Split (corrected)
**65% acquisition pool / 35% test, NO validation set** (the earlier ~5% val is
folded into test). New split fingerprint recorded. Earlier hashing-feature
numbers are **provisional Step-2 pilot** results on the old split and are kept,
clearly labeled, not overwritten.

### Duplicates (corrected, D-019)
**Drop** conflicting-label duplicate-text groups entirely (ambiguous truth),
before splitting; report rows and positives affected. (Replaces Step-2
positive-wins, which is retained only to reproduce the pilot.)

### Embeddings
BGE-small-en-v1.5 @ pinned commit `5c38ec7c…`, **CLS pooling**, L2-normalized,
max_length 256, batch 64. Full deduplicated dataset embedded once, cached
content-addressed (ordered ids + per-row text hashes + preprocessing +
revisions), stored without pickled objects, loaded `allow_pickle=False`, stale
caches refused. Actual wall-clock/throughput/length stats recorded.

### Proxy
LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000).

### Metrics & stats
AP primary; F1@0.5 secondary diagnostic (not deployment-optimal). S0: 20 seeds,
failure rate with **Wilson 95% CIs**, conditional AP (+success count), ITT AP
(random-rank fallback, theoretical E[AP] ≈ prevalence). S1: 3 paraphrases
reported separately; test-item resampling for test-set uncertainty; no
paired-seed S0-vs-S1 significance.

### References
Zero-shot query AP (rank test by query similarity, no labels); fully-supervised
reference **ceiling** (LR on all pool gold labels — a model-family reference, not
a mathematical maximum).

### Matched-composition controls (Part 7)
For every eligible S0 and S1 run: ≥200 matched draws (benchmark 20 first; if 200
infeasible, use the largest feasible count and report Monte-Carlo SEM). Record
all draws, sampler percentile (mid-rank tie rule), selection effect, k/m,
positive-depletion fraction. k=0 runs: percentile N/A, ITT fallback, no fake
proxy. S1 diagnostics: pos-fixed and neg-fixed controls. Controls are
retrospective; never influence acquisition.

---

## Step 3B addendum (frozen 2026-11-30, BEFORE examining S2/S3 results)

**Goal:** compare S2 (greedy relevance feedback) vs S3 (exploration-balanced
feedback) across three datasets, preserving S0/S1. Same BGE model + embedding
config for all methods.

### Scientific-validity invariants (Part A)
- Samplers receive ONLY a `SamplerFeatures` (ids + ID-aligned embeddings +
  public meta). `FrozenFeatures` (holds y_pool/y_test) is NEVER passed to a
  sampler. The context rejects any feature object exposing `y_pool`/`y_test`.
- The runner trains/evaluates from the `GoldLabelStore` authoritative revealed
  record and **reconciles** sampler-reported ids/labels/order/uniqueness/budget,
  failing loudly on disagreement. Query similarity only ORDERS candidates; it
  never becomes a training label (no pseudo-positives).
- Complete raw artifacts saved per trajectory (A4): full ordered acquired ids +
  gold labels, per-checkpoint ids/labels/test_scores, all matched-control AP
  arrays, pos-fixed/neg-fixed control arrays, and model/dataset/split/query/
  protocol/source revisions.

### Sampler definitions (FROZEN)
- **Batch size = 25.** Cold start: acquire in the frozen S1 query-similarity
  order until BOTH classes are observed; all cold-start labels count toward B.
- **S2 greedy:** after both classes seen, fit LR on acquired gold labels, score
  remaining unlabeled pool, acquire top-25 by predicted P(pos), tie-break by id,
  refit each batch. One anytime trajectory to 1,000.
- **S3 exploration-balanced:** identical to S2 except each batch = **19 exploit +
  6 uniform-random** from the remaining unlabeled pool (cold-start uses query
  ranking for the 19). All 25 count toward B. No duplicates.
- **LR hyperparameters (FROZEN):** class_weight="balanced", C=1.0, max_iter=1000.
- **Budget checkpoints (FROZEN):** 100, 250, 500, 1000.
- **Seeds:** S2 deterministic (no seed replicates). S3: 10 stochastic seeds per
  frozen paraphrase (subject to measured feasibility).

### Datasets & predicates (FROZEN)
- **Jigsaw `threat`** — existing frozen split/embeddings/queries.
- **Civil Comments** — ~120k reproducible subsample; predicate toxicity ≥ 0.5;
  fixed split + thinning seed; primary acquisition prevalence 0.3% by uniformly
  removing positives from the POOL ONLY (test at natural prevalence);
  prevalence-adjusted AP at 0.3% target. 3 frozen paraphrases.
- **20 Newsgroups** — binary positive = {rec.autos, rec.motorcycles,
  rec.sport.baseball, rec.sport.hockey}; headers/footers/quotes removed; pool
  thinned to ~1% positives; independent test; 3 frozen paraphrases; report
  coverage of the 4 subtypes; class/newsgroup names MUST NOT leak into
  sampler-facing features.

### Matched-control randomization (FROZEN)
Target 200 draws/eligible run (benchmark first; auto-scale to a time budget,
report MC SEM). Common-random-number seed derived from
`(dataset, setting, budget, k, m)` so methods acquiring the same (k,m) get
comparable control distributions. k=0: no model, predeclared ITT fallback, no
fabricated percentiles. Controls are retrospective; never influence acquisition.

### Main comparison (FROZEN, predeclared)
Primary: **S3 − S2 in intention-to-treat AP at budget 1,000**, reported per
dataset × frozen paraphrase, with shared stratified test-set bootstrap intervals.
Consistency criterion (NOT familywise error control): an exploration advantage is
supported if the S3−S2 interval excludes zero at B=1000 for ≥2 paraphrases in ≥2
independent dataset sources. The discovery-vs-quality claim additionally requires
S3 improving proxy quality while acquiring FEWER positives. Report all outcomes
incl. null/negative. Table-level retrieval uses the fixed 0.5 threshold (F1@0.5
secondary); no oracle-tuned threshold for deployable retrieval.

### Deferral
S4 (cluster-adaptive hybrid) is NOT implemented in Step 3B unless all essential
requirements are met with time to spare; the original hybrid proposal is
preserved and its deferral documented.

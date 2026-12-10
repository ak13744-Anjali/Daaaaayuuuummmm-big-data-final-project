# EXPERIMENT DESIGN

**Project:** Query-Guided Adaptive Sampling for Rare-Positive Semantic Filters
**Date:** 2026-11-28 · **Stage:** Step 1 (design only — nothing run)

Design precedes implementation. Nothing here has been executed; all numbers in
this file are *targets/analyses*, not results.

---

## 1. Methods to compare

All methods share: the **same embeddings**, the **same labeling oracle** (gold
simulation unless stated), the **same budget**, and the **same LR proxy**
(embedding → `LogisticRegression(class_weight="balanced")`). Only the
**acquisition strategy** differs. This isolates sampling as the independent
variable.

### Baseline 1 — Random sampling (essential baseline, from Chung)
Sample `b` records uniformly at random from the acquisition pool, label them,
train the LR proxy. This is Chung's default.

### Baseline 2 — Query-guided sampling
Embed the predicate string (e.g. "this comment contains a genuine threat"),
rank acquisition-pool records by **cosine similarity** to the query embedding,
acquire the top-`b`. Train the same LR proxy.
- Similarity: cosine on L2-normalised embeddings.
- Near-duplicate handling: de-duplicate by (exact hash) then (embedding-NN
  threshold) so the budget is not spent on copies.

### Baseline 3 — Adaptive cluster sampling, no query init (LTS-style, LR proxy)
k-means cluster the pool embeddings once. Use a **Thompson-sampling bandit** over
clusters where each cluster's reward ~ its observed positive rate (Beta
posterior). Within the chosen cluster, select the record the current proxy
scores highest (exploit) with an exploration fraction for unlabeled/low-coverage
clusters. Retrain the **LR proxy** each round (cheap). This is LTS's structure
with BERT replaced by LR — a **reimplementation/adaptation**, not a replication.

### Proposed — Query-guided adaptive cluster sampling
1. **Query-informed init:** seed the first rounds using query-similarity
   (Baseline 2) to find initial positives fast.
2. **Cluster-aware exploration:** Thompson bandit over clusters (Baseline 3).
3. **Adaptive acquisition:** bandit rewards updated from acquired labels.
4. **LR proxy retraining** each round.
5. **Anti-concentration guard:** cap the fraction of the budget any single
   cluster may consume, and reserve an exploration quota for unseen clusters
   (motivated by SEALS/AnchorAL local-exploration limits).

Not assumed best — the ablations exist to test whether each piece helps.

### Stronger comparison — LTS-inspired baseline (optional)
If time permits, an **LTS reimplementation with the same LR proxy** for a
like-for-like comparison. We will clearly label it **reimplementation/adaptation**
(not exact replication — different proxy, embeddings, teacher, datasets). A
direct run of the authors' code is a separate "published-result comparison" only.

**Replication vocabulary (used consistently in the paper):**
- *Exact replication* — same code, data, settings. (We do none.)
- *Reimplementation* — our code, same algorithm. (LTS-LR, if built.)
- *Adaptation* — algorithm modified (LR proxy, query init).
- *Published-result comparison* — cite their numbers, don't rerun.

---

## 2. Ablations (small, controlled)

| Ablation | Removes | Tests gap |
|---|---|---|
| No query init | step 1 | G2 (does query seeding help?) |
| No adaptive cluster selection | bandit → round-robin/random cluster | value of adaptivity |
| No anti-concentration guard | step 5 | G3 (mode collapse / diversity) |
| Exploration ratio ∈ {0.1, 0.25, 0.5} | — | exploration/exploitation trade-off |
| Cluster count k ∈ {25, 50, 100} | — | sensitivity to k |
| Budget ∈ {100, 250, 500, 1000} | — | budget sensitivity |

Priority: few well-controlled ablations over many noisy ones.

---

## 3. Labeling budgets

`{100, 250, 500, 1000}` labels. Justified by the random-sampling analysis
(`DATASET_AUDIT.md`): at Jigsaw `threat` (0.30%), 100 labels find zero positives
74% of the time, so budgets below ~500 mainly probe the failure regime (which is
itself interesting), and ≥500 is where differences in discovery become
measurable.

---

## 4. Random seeds & statistics

- **20 independent seeds** for stochastic methods where runtime allows
  (superseding the earlier "≥5"; see PROTOCOL §6 and D-008 update). Every seed
  recorded in `EXPERIMENT_LOG.md`.
- Report **mean ± std** and CIs.
- **Paired comparisons only when pairing is meaningful.** Note: adaptive
  samplers do NOT share an identical acquisition trajectory just by sharing a
  seed (their path depends on revealed labels), so same-seed pairing is valid
  for random but not a general guarantee.
- **No significance claim** without a stated test; five seeds are not treated as
  sufficient for significance. Deterministic query methods are evaluated over
  frozen paraphrases, which are NOT a representative random sample of queries.

---

## 5. Evaluation metrics

### Sampling effectiveness (on the acquired set)
- Positives found; positives per label acquired (label efficiency).
- Distinct positive **subtypes** discovered (Jigsaw six labels) — a human-backed
  diversity signal.
- **Positive-cluster coverage** = # distinct clusters containing an acquired
  positive, explicitly flagged as a **proxy** for semantic diversity (not ground
  truth).

### Classifier performance (on untouched human-labeled test set)
- Precision, Recall, **F1**, **PR-AUC / average precision** (preferred under
  imbalance), confusion matrix.
- Explicit handling of **"only one class acquired"** → proxy cannot train
  (recorded as a failure, not imputed).
- **Threshold selection on the validation set only**, never on test. Default:
  threshold maximising validation F1; report the chosen threshold per run.

### Efficiency (measured, not LR-training-only)
Decompose and time separately: embedding generation, clustering, query
embedding, sample selection, (LLM labeling latency in real mode), proxy
training, proxy inference, total wall-clock. Report:
- **First-query cost** (cold: embed + cluster + sample + train).
- **Amortized cost** (warm: embeddings + clusters cached, reused across
  prevalence/method/seed).
- Monetary cost **estimated** in gold mode; **measured** (tokens × price) in real
  mode. Never claim a speedup from LR-training time alone.

### Statistical evaluation
Repeated seeds, paired comparisons, CIs, error analysis of failure cases, and
results stratified by prevalence level. Failures documented, never hidden.

---

## 6. Teacher labeling — two explicitly separate modes

> Status: only Mode G was run. Mode R was designed but never executed, and its code is not part of this submission.

**Mode G — Gold-label simulation (primary).** Existing human labels act as the
acquisition oracle: when the sampler selects a record, we "reveal" its stored
gold label. Reproducible, free, deterministic per seed. **Always labeled as
simulation** in results; never reported as real LLM labeling.

**Mode R — Real LLM teacher (optional, budgeted).** An actual LLM labels a small
selected subset. Records: model id, prompt template + version, inference
settings, attempted calls, successful labels, invalid outputs, retries, tokens,
latency, cost, and **agreement with human gold**. Same teacher + prompt across
compared methods. Mode G results are never substituted for Mode R results.
The planned prompt design used a fixed instruction, a delimited data field and structured,
validated output, so that dataset text cannot alter the instruction.

---

## 7. Leakage prevention (hard rules)

Three disjoint partitions, fixed before any experiment:
- **Acquisition/training pool** — sampler sees *features/embeddings only*;
  labels revealed one at a time *only* when a record is selected.
- **Validation set** — threshold + hyperparameter selection only.
- **Held-out test set** — human-labeled, untouched; used once for final metrics.

Test labels may never influence sampling, training, clustering, hyperparameters,
threshold selection, or method design.

**Preprocessing scope:** for the **primary** evaluation, fit embeddings
standardisation / clustering on the **acquisition pool only**. If any
unsupervised step uses test features (transductive), it is **disclosed and
justified**; the default avoids it.

**Leakage/contamination tests (to implement in `tests/`):**
- Assert the sampler API has no access path to gold labels of unselected rows.
- Assert train/val/test id-sets are disjoint.
- Duplicate-contamination check: no exact/near-duplicate shared across splits
  (hash + embedding-NN).
- Assert threshold is chosen from validation, not test.

---

## 8. Reproducibility safeguards

- Every run keyed by `(dataset, predicate, prevalence, method, budget, seed)`.
- Cache: embeddings (biggest win), k-means assignments (predicate-independent),
  real-LLM labels keyed by `(row_id, predicate, model, prompt_version)`, and
  final predictions/metrics per run — so a crashed run or a remade figure never
  forces a full rerun (per team notes).
- Config files (YAML) in `configs/`; code revision + environment logged per run.
- Fixed global seed plumbed through numpy / sklearn / sampler.

---

## 9. Experiment catalogue (planned IDs)

| ID | Dataset | Predicate | Purpose |
|---|---|---|---|
| E-A1 | Civil Comments | fixed θ, prevalence ∈ {5,1,0.5,0.1}% | where proxy breaks (G1,G4,G7) |
| E-A2 | Civil Comments | θ ∈ {0.5,0.8} | predicate-difficulty (separate) |
| E-J1 | Jigsaw | `threat` | sharpest needle, all methods |
| E-J2 | Jigsaw | `identity_hate`, `severe_toxic` | robustness across rare labels |
| E-JD | Jigsaw | subtype diversity | G3 (mode collapse) |
| E-M1 | Toxic Conversations | "toxic" | Chung-style anchor baseline |
| E-EFF | all | — | efficiency decomposition + amortization (G5) |
| E-NOISE | Civil/Jigsaw | label-noise injection | G6 (noisy teacher) |
| E-R (opt) | small subset | — | real-LLM slice + gold agreement (G6 real) |
| E-BEIR (opt) | SciFact/FiQA | per-query relevance | judged-pool-only eval |

---

## 10. Step 1.5 methodological corrections

These supersede any conflicting detail above; earlier text is kept for history.

### 10.1 Fair labeling budgets
All labels acquired **for training** count toward the **same budget B**:
initialization, pilot, query-seeded, random-exploration, and adaptive-acquisition
labels. A method that "warms up" with extra seed labels is **not** more
label-efficient — those seeds are spent from B. Any separately provided labeled
**validation/calibration** set has its **size and supervision cost disclosed**
per run and is never folded into B silently. We will not call methods equally
label-efficient when their total supervision differs.

### 10.2 Validation & threshold selection
Disjoint pools: acquisition/training, (optional) validation/calibration, and a
final untouched test pool. For the **primary** study the classifier decision
threshold is **fixed at 0.5**, explicitly labeled a *baseline operating point*.
We also report **threshold-independent average precision / PR-AUC** as the main
imbalance-robust metric. We do **not** tune thresholds on test, and do **not**
auto-optimise F1 on tiny validation sets that contain almost no positives. A
future validation-threshold experiment is documented separately **with its own
supervision budget**.

> Note: this revises §5's "threshold = argmax validation F1" default. Rationale:
> under extreme rarity, validation sets hold too few positives for a stable F1
> argmax; a fixed 0.5 + reported AP is more honest. (DECISION_LOG D-010.)

### 10.3 Gold-label simulation oracle (contract)
The oracle reveals a training label **only** after the sampler selects that
record. The sampler **never** receives the full training-label array; gold labels
are reachable **only** through the oracle. The oracle tracks: selected record
IDs, acquired labels, acquisition order, remaining budget, and oracle-call count.
No record is counted twice. All oracle results are tagged
**"SIMULATED GOLD-LABEL ORACLE — NOT LLM LABELING."**

### 10.4 Positive diversity (deferred)
Overlapping Jigsaw labels are **not** treated as distinct semantic subtypes of
the target. For now we record only: positive counts, duplicate rates, and
**embedding-cluster coverage as a labeled proxy** for diversity. True
subtype-diversity experiments are **reserved for a dataset with explicit distinct
subclasses (20 Newsgroups one-vs-rest combined target)** and are **not
implemented yet**.

### 10.5 Class imbalance & single-class failure
Baseline proxy: `LogisticRegression(class_weight="balanced")`. Documented limit:
class weighting rebalances *acquired* labels; it does **not** correct *acquisition
bias*. If only one class is acquired: do not fabricate the missing class, do not
inject known positives; record status `single_class_failure`, still record all
sampling statistics, and never report a successful classifier. Measured scores
and failures are kept distinct.

### 10.6 Statistical testing
Record multiple seeds and report variability (mean ± std, CIs). Do **not** claim
significance merely from 5 seeds. Do **not** assume future adaptive samplers can
replay an identical acquisition history from the same seed (their trajectory
depends on labels revealed so far). No cherry-picking of runs.

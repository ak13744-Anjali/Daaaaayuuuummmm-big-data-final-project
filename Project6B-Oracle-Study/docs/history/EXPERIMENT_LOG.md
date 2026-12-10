# EXPERIMENT LOG

One row per run. **No experiments have been run yet (Step 1).** The template
below is the required schema; it will be appended to as runs execute.

## Schema

| Field | Meaning |
|---|---|
| exp_id | e.g. E-J1-threat-random-b500-s0 |
| dataset | Civil Comments / Jigsaw / Toxic Conversations / … |
| predicate | the semantic filter definition |
| method | random / query / cluster-bandit / proposed / ablation-* |
| embedding_model | e.g. BGE-small-en-v1.5 |
| teacher | gold-sim / openai:… / google:… (+ prompt version) |
| proxy | LogReg(class_weight=balanced) |
| budget | 100 / 250 / 500 / 1000 |
| prevalence | natural / 5% / 1% / 0.5% / 0.1% |
| seed | integer |
| hyperparams | k, exploration_ratio, max_iter, threshold-source |
| environment | OS / py / hardware / lib versions |
| code_revision | git SHA |
| runtime | per-stage + total wall-clock |
| output_paths | results/… , figures/… |
| results | positives_found, P, R, F1, PR-AUC, … |
| status | OK / NO_POSITIVES / NO_NEGATIVES / TRAIN_FAIL / INVALID / INTERRUPTED |

## Runs

### Step 1.5 — SMOKE TESTS (SIMULATED GOLD-LABEL ORACLE — NOT LLM LABELING)

**Oracle:** simulated gold labels. **NOT real LLM labeling.** Dataset is a
**SYNTHETIC fixture** (positives carry a marker token) — a test fixture, **not a
research dataset**. These results validate the pipeline, not a research claim.

- Config: synthetic, prevalence 5%, n=2000 (train 1400 / val 300 / test 300),
  feature_backend=hashing, threshold=0.5, LR(class_weight=balanced).
- Fixture built with fixed seed 12345 (same pool/split across acquisition seeds);
  only the sampler seed varies. Env: Python 3.13.7, macOS arm64 M4, sklearn 1.9.1,
  git d80bdd8. Artifacts: `results/smoke_synthetic/*.json`.

| budget | seed | positives_found | status | F1 | AP |
|---|---|---|---|---|---|
| 50 | 0 | 4 | ok | 0.211 | 0.138 |
| 100 | 0 | 4 | ok | 0.158 | 0.146 |
| 250 | 0 | 12 | ok | 0.279 | 0.372 |
| 50 | 1 | 5 | ok | 0.054 | 0.097 |
| 100 | 1 | 5 | ok | 0.067 | 0.108 |
| 250 | 1 | 13 | ok | 0.474 | 0.575 |
| 50 | 2 | 4 | ok | 0.389 | 0.299 |
| 100 | 2 | 11 | ok | 0.593 | 0.602 |
| 250 | 2 | 15 | ok | 0.750 | 0.869 |
| 50 | 3 | 2 | ok | 0.222 | 0.425 |
| 100 | 3 | 7 | ok | 0.409 | 0.609 |
| 250 | 3 | 14 | ok | 0.765 | 0.914 |
| 50 | 4 | 1 | ok | 0.000 | 0.068 |
| 100 | 4 | 3 | ok | 0.242 | 0.138 |
| 250 | 4 | 11 | ok | 0.606 | 0.628 |

**Observation (genuine):** at budget 50, few positives (1–5) ⇒ poor, high-variance
F1 (0.00–0.389); at budget 250, more positives (11–15) ⇒ higher F1/AP. Consistent
with the hypothesis under test (G8) but on a synthetic fixture only — **not** a
research result. No single_class_failure occurred at 5% prevalence; expected to
appear at lower prevalence / smaller budgets (to be exercised on real Jigsaw
`threat` where threat ≈ 0.30%).

### Embedding throughput — MEASURED (not assumed)

| setting | device | rows/sec |
|---|---|---|
| 64 short texts, batch16, warm | MPS (M4) | ~662 |
| 512 longer texts (20–80 words), batch32, warm | MPS (M4) | **~176** |

**Extrapolated** (warm steady-state; real text may be longer): 100K rows ≈ **9.5
min**, Jigsaw 160K ≈ **15 min**, Civil Comments 2M ≈ **~3 h**. This **refutes**
the team-notes assumption "100K rows in a few seconds" (off by ~100×). Confirms
embedding caching is essential and that we embed Jigsaw/subsampled Civil Comments
first. BGE-small-en-v1.5 embed dim = 384.

---

## Step 2 — REAL-DATA random baseline (S0), Jigsaw `threat`

**SIMULATED GOLD-LABEL ACQUISITION — NOT LLM LABELING.** Real dataset (not
synthetic). Source: public HF mirror `tasksource/jigsaw_toxicity` of the
ORIGINAL challenge train split — **159,571 rows verified**, prevalences match
Step-1 figures exactly (threat 0.300%/478, identity_hate 0.880%/1405,
severe_toxic 1.000%/1595, toxic 9.584%, obscene 5.295%, insult 4.936%), 0
duplicate ids, 0 missing text, all labels strictly {0,1} (no -1 in train split).

- **Dedup (before split):** 258 exact-text duplicates removed; 6 conflicting-
  label text groups (12 rows) resolved by positive-wins policy (D-014).
  159,571 → 159,313 rows.
- **Split:** fixed stratified ~65/35, split_seed=0, fingerprint `13b92ac18927af17`.
  Pool N=103,553 (prev 0.0030) | test N=47,396 (prev 0.0030) | val N=8,364 (not tuned).
- **Features:** HashingVectorizer (1,2)-grams, 4096 dims, L2, stateless
  (offline; embedding backend available but not used for this run).
- **Proxy:** LogisticRegression(class_weight="balanced"), threshold 0.5.
- **Grid:** budgets {100,250,500,1000} × **20 seeds** = 80 runs.
- **Runtime:** featurize pool+test once 10.7s; 80 runs in **11.5s** total
  (M4, hashing features, no embedding). git `9ef67a9` (pre-Step-2-commit).
- Artifacts: `results/jigsaw_threat_random/*.json` (+ `summary.json`),
  `figures/jigsaw_threat_random_ap_vs_budget.png`.

| budget | positives μ±σ | failure rate | conditional AP | ITT AP |
|---|---|---|---|---|
| 100 | 0.2 ± 0.4 | **80%** | 0.029 | 0.008 |
| 250 | 0.8 ± 0.8 | 45% | 0.043 | 0.025 |
| 500 | 1.6 ± 1.4 | 25% | 0.050 | 0.038 |
| 1000 | 3.0 ± 1.8 | **5%** | 0.067 | 0.064 |

**Genuine observations (not a method claim):**
- The measured **80% zero-positive failure rate at B=100** closely matches the
  Step-1 hypergeometric prediction (~74% P(0 positives) at threat prevalence;
  slightly higher here at the measured 0.30% on 103K pool).
- Conditional AP sits just above the random-ranking reference (≈ prevalence
  0.0030) even at B=1000 — random sampling barely learns `threat`. This is the
  needle-in-a-haystack failure regime, exactly where an adaptive sampler *might*
  help (to be tested in Step 3 — NOT claimed here).
- Seed variance is large (σ ≈ positive count), confirming the ≥20-seed plan.

**Matched-composition infra check (random baseline, representative seed 10):**
selection-associated AP effect ≈ 0 / noise (−0.003 to −0.044), as expected since
random selection has no selection signal. Confirms the Part-D decomposition
pipeline is wired correctly. (This is an infrastructure check, not a result.)

> **Step-3A CORRECTIONS to the Step-2 observations above (Part 8):**
> - The "80% zero-positive at B=100" wording (and the Step-1.5 phrasing) framed
>   the failure rate partly as a *prevalence discrepancy*. Correction: the
>   failure rate is driven by **prevalence × budget with large seed variance**
>   (binomial), reported in Step 3A with **Wilson 95% CIs** (e.g. 75%
>   [0.53,0.89] at B=100). It is sampling variability at low expected counts,
>   not a dataset discrepancy.
> - "random sampling barely learns threat" was stated **without a reference
>   ceiling**. Correction: the Step-3A fully-supervised ceiling is **AP 0.390**;
>   S0 @1000 (BGE) reaches AP 0.141 ≈ 36% of ceiling. "Barely learns" should be
>   read relative to that ceiling, not in absolute terms.
> - The Step-2 matched-composition was a **single S0 seed × 5 draws** and does
>   **NOT** validate the decomposition. Correction: Step 3A runs **62 runs × 200
>   draws** with percentiles + MC SEM; only that larger run supports any
>   interpretation.
> - Any earlier note implying sparse hashing features were "fixed" was premature
>   while `.toarray()` remained. Correction: densification is **removed** in
>   Step 3A (sparse CSR default); see D-022.

> Interpretation caution: AP values here are tiny and seed-variable; we draw no
> significance conclusions. The result characterizes random sampling's failure,
> nothing more.

---

## PROVENANCE WARNING — Step 2 pilot results

The Step-2 Jigsaw `threat` results (`results/jigsaw_threat_random/`, logged
above) were produced by code that had **not yet been committed**; their saved
`git_revision` field reads `9ef67a9` (the Step-1.5 commit), which is **incorrect
provenance**. We do **not** rewrite those files' historical metadata. They are
hereby labeled **provisional Step-2 PILOT measurements** using:
  - hashing features (NOT BGE embeddings),
  - the OLD split (65% pool / ~5% val carved from test / ~30% test),
  - positive-wins duplicate resolution (D-014).
They are **not** comparable 1:1 to Step-3A BGE results (different features,
split, and dedup policy). Step 3A onward records exact commit + dirty flag +
diff hash per run (D-024).

## Step 3A — data/embedding manifest (dedup + split corrected)

- Source pinned: `tasksource/jigsaw_toxicity` @ `d72c9a21…`.
- Dedup policy = **drop_conflicts** (D-019): 264 rows removed.
- Split = **65/35, NO val** (D-020): pool N=103,550, test N=55,757,
  split_fingerprint `31b92dad9bc03e1d`.
- Embeddings: BGE-small @ `5c38ec7c…`, CLS, L2, max_length 256, batch 64.
  Measured throughput/timing recorded in `.cache_embeddings/manifest_threat.json`
  and in `results/step3a_jigsaw_threat/summary.json`.

---

## Step 3A — BGE S0 vs S1 + references + matched controls (REAL DATA)

**SIMULATED GOLD-LABEL ACQUISITION — NOT LLM LABELING.** Jigsaw `threat`,
source `tasksource/jigsaw_toxicity`@`d72c9a21…`. Dedup=drop_conflicts
(264 removed: 258 exact dups + 6 conflicting groups/12 rows/6 positives dropped).
Split 65/35 NO val, fingerprint `31b92dad9bc03e1d`: pool N=103,550 (prev 0.0030),
test N=55,757 (prev 0.0029). BGE-small@`5c38ec7c…`, CLS, L2, max_length 256.
Proxy: LR(class_weight=balanced, C=1.0, max_iter=1000), threshold 0.5.
Code committed `605f111` (clean tree) before the run.

### Embedding cost (MEASURED)
Full embed (159,307 rows) on **CPU** = **5,172.9s (~86 min), 30.8 rows/s**.
Jigsaw comments are long (mean 65 / p95 207 / max 795 words), so throughput is
~6× lower than the earlier short-text benchmark — the warning not to extrapolate
short-text throughput was correct. NOTE: MPS embedding **stalled** after an
initial burst on this machine (sustained batched inference); CPU was reliable.
Cache hit on re-load = 0.13s. Cache files: pool 167 MB, test 90 MB.

### S0 random (20 seeds) — AP primary, Wilson failure CIs
| budget | pos μ | fail% (Wilson 95%) | cond AP (n succ) | ITT AP |
|---|---|---|---|---|
| 100 | 0.2 | 75% [0.53,0.89] | 0.097 (n=5) | 0.027 |
| 250 | 0.7 | 50% [0.30,0.70] | 0.083 (n=10) | 0.043 |
| 500 | 1.6 | 15% [0.05,0.36] | 0.105 (n=17) | 0.090 |
| 1000 | 3.0 | 0% [0.00,0.16] | 0.141 (n=20) | 0.141 |

### S1 query top-K (3 FROZEN paraphrases, deterministic — reported separately)
| query | b=100 | 250 | 500 | 1000 |
|---|---|---|---|---|
| q1_plain | fail | 0.016 | 0.031 | 0.190 |
| q2_intent | fail | 0.009 | 0.207 | 0.255 |
| q3_direct | 0.092 | 0.259 | 0.253 | 0.290 |
(positives at b=1000: q1=4, q2=10, q3=17.)

### References
- Zero-shot query AP (rank test by query sim, NO labels): q1 0.0033, q2 0.0064,
  q3 0.0118 — barely above prevalence; similarity alone is a weak classifier.
- **Fully-supervised reference** (LR on ALL pool gold labels): **AP 0.390**
  — a same-model-family reference point, NOT a performance ceiling or a
  mathematical maximum (a different model/features could score higher).

### Matched-composition (62 eligible runs × 200 draws; 24 ms/draw)
- S0 percentiles scatter across [0.02, 0.96] around matched controls — consistent
  with random selection having NO systematic selection signal (as it should).
  NOT claimed as a conclusive uniformity test (only 20 seeds).
- S1 `q3_direct`: selection effect POSITIVE (+0.03 to +0.07), percentile 0.75–0.92.
  `q1_plain` at b=250/500: percentile 0.01, selection effect −0.10 to −0.13 — a
  bad paraphrase actively HURTS vs matched random composition.
- **S1 diagnostics** (q3_direct): pos_fixed AP ≈ sampler AP (0.25–0.28), neg_fixed
  AP collapses to ~0.10 — the AP advantage comes from WHICH POSITIVES are
  selected, not the negatives. (Descriptive; Step 3B will build on this.)

### Interpretation guardrails
- "AP 0.14" (S0 @1000) is now interpretable against the **0.39 ceiling** (~36%).
- The S0 failure rate (75% @100) is reported with its Wilson CI and is a
  prevalence+budget effect with large seed variance, not pure sampling noise.
- This S0-vs-S1 comparison does NOT test the primary hypothesis (Step 3B does).

---

## Step 3B-1 — S2 greedy vs S3 exploration-balanced (Jigsaw `threat`, BGE)

**SIMULATED GOLD-LABEL ACQUISITION — NOT LLM LABELING.** Cached BGE embeddings
(split fp `31b92dad9bc03e1d`; cache re-load 0.27s). Pool 103,550 (prev 0.0030),
test 55,757 (prev 0.0029). Proxy LR(balanced, C=1.0, max_iter=1000), threshold
0.5. Batch 25; cold start = frozen S1 query order until both classes seen; S3 =
19 exploit + 6 random/batch. S2 deterministic (3 paraphrases); S3 = 3 paraphrases
× 10 seeds. Anytime trajectories to 1000, evaluated at 100/250/500/1000.
Features-only interface (A1) + authoritative reconciliation (A2) — all 33
trajectories reconciled True. Raw artifacts saved (A4).

### AP by budget (S2 deterministic; positives in parens)
| paraphrase | b=100 | 250 | 500 | 1000 |
|---|---|---|---|---|
| q1_plain | NA (0) | 0.185 (3) | 0.345 (109) | 0.417 (211) |
| q2_intent | NA (0) | 0.012 (2) | 0.331 (107) | 0.412 (207) |
| q3_direct | 0.266 (23) | 0.357 (98) | 0.401 (172) | 0.423 (223) |

### AP by budget (S3 mean over 10 seeds)
| paraphrase | b=100 | 250 | 500 | 1000 |
|---|---|---|---|---|
| q1_plain | NA (0) | 0.043 (3.1) | 0.326 (92) | 0.401 (190) |
| q2_intent | NA (0) | 0.012 (2.1) | 0.317 (88) | 0.400 (192) |
| q3_direct | 0.275 (16) | 0.329 (81) | 0.397 (152) | 0.416 (212) |

### PRIMARY comparison — S3 − S2 ITT AP @ budget 1000 (per paraphrase)
| paraphrase | S2 ITT (pos) | S3 ITT mean±std (pos) | Δ (S3−S2) | shared test-bootstrap (S3 seed0 − S2) 95% CI |
|---|---|---|---|---|
| q1_plain | 0.417 (211) | 0.401±0.003 (190) | −0.016 | [−0.029, −0.006] |
| q2_intent | 0.412 (207) | 0.400±0.004 (192) | −0.012 | [−0.017, −0.000] |
| q3_direct | 0.423 (223) | 0.416±0.001 (212) | −0.006 | [−0.013, +0.005] |

### Genuine findings (one dataset — NOT a conclusion)
- Relevance feedback (S2/S3) finds positives FAR better than S0/S1: by budget
  1000, S2 acquires ~210 positives (S0 random ~3, S1 best ~17), and AP reaches
  ~0.42 — at/above the 3A supervised-pool ceiling (0.39) because the feedback
  loop concentrates training on positives rather than a random pool sample.
- **Exploration (S3) does NOT help here**: Δ is negative for all 3 paraphrases
  (−0.006 to −0.016); the S3−S2 bootstrap CI excludes 0 for q1 and q2 (greedy
  slightly better), straddles 0 for q3. S3 also found FEWER positives (190–212
  vs 207–223). So on Jigsaw `threat` the discovery-vs-quality tradeoff is NOT
  demonstrated; exploration is marginally harmful.
- Per the predeclared consistency criterion (≥2 paraphrases in ≥2 datasets),
  **no cross-dataset conclusion** — Civil Comments + 20NG (Stage 3B-2) needed.
- Cold-start failures (b=100) where <2 classes seen: q1/q2 (0 positives in first
  100 query-ranked rows) → single_class_failure, honestly recorded, ITT fallback.

Runtime: 33 trajectories in the single run (cached embeddings). Matched-
composition + near-duplicate analyses deferred to Stage 3B-3.

---

## Step 3B-1 CORRECTIONS to earlier Step-3A wording (Part A5)

These qualify (do not delete) claims in the Step-3A section above:

- **"S1's AP gain comes from WHICH POSITIVES are selected"** (3A S1 diagnostics):
  OVERSTATED. The pos-fixed/neg-fixed diagnostics are descriptive and the two
  controls are not independent; positive and negative selection **interact**
  (the LR decision boundary depends on both). Correct reading: the diagnostics
  are *consistent with* positive selection mattering more for q3_direct, but do
  **not** isolate it as the sole cause.
- **"bad paraphrase"** for q1_plain: retract the retrospective label. q1_plain is
  not "bad"; it simply ranks differently, and its disadvantage is budget- and
  dataset-dependent (note it catches up by b=1000 under S2). Avoid
  value-laden post-hoc labels on frozen paraphrases.
- **Random failure rate "deviating" framing:** the S0 failure rates match
  binomial sampling theory at low expected positive counts; we do NOT claim any
  meaningful deviation from theory — only that variance is large.
- **S0 matched-control "confirms the pipeline is wired correctly"** (Step-2
  wording): the S0 matched-control scatter is *consistent with* no systematic
  selection signal; it does **not** establish complete correctness of the
  decomposition. Correctness rests on unit tests + the larger 3A/3B control runs.
- **Positive/negative selection interaction:** documented — matched-composition
  fixes (k,m) but selection of specific positives AND negatives jointly
  determines AP; effects are not additively separable.

---

## Step 3B-2 — THREE-DATASET S0–S3 study (corrected S3 cold-start + two-level bootstrap)

**SIMULATED GOLD-LABEL ACQUISITION — NOT LLM LABELING.** All runs: features-only
interface (A1), authoritative reconciliation (A2), BGE-small@`5c38ec7c…` CLS/L2
max_length 256, LR(balanced, C=1.0, max_iter=1000), threshold 0.5. S0=20 seeds;
S1=3 paraphrases; S2=3 paraphrases (deterministic); S3=3 paraphrases × 10 seeds.
Budgets 100/250/500/1000. Primary endpoint: S3−S2 @1000 via two-level bootstrap
(2000 resamples, shared stratified paired test resamples; statistic = mean over
10 S3 seeds − deterministic S2). Prevalence-adjusted AP for thinned datasets.

### Datasets (measured)
| dataset | source@rev | pool N (prev) | test N (prev) | metric |
|---|---|---|---|---|
| Jigsaw threat | tasksource/jigsaw_toxicity@d72c9a21 | 103,550 (0.30%) | 55,757 (0.29%) | AP |
| Civil Comments (tox≥0.5) | google/civil_comments@f2970eb3 (CC0) | 71,653 thinned to **0.30%** (215 pos) | 41,806 **natural 7.99%** | prevalence-adj AP @0.3% |
| 20 Newsgroups (4 rec.* classes) | sklearn fetch_20newsgroups | 9,467 thinned to **1.0%** | 6,388 **natural 21.0%** | prevalence-adj AP @1% |

Embedding (CPU, measured): Jigsaw 86 min/30.8 rps; Civil 60 min/31.5 rps; 20NG
9 min/28.3 rps. Comments long (Jigsaw p95 207 words); MPS stalled, CPU reliable.

### PRIMARY: S3 − S2 ITT AP @ budget 1000 (two-level bootstrap 95% CI)
| dataset | q1 | q2 | q3 |
|---|---|---|---|
| Jigsaw | **−0.016** [−0.029,−0.004] excl0 | **−0.013** [−0.025,−0.003] excl0 | −0.006 [−0.014,+0.003] incl0 |
| Civil  | −0.000 [−0.001,+0.001] incl0 | −0.007 [−0.019,+0.001] incl0 | **−0.017** [−0.031,−0.005] excl0 |
| 20NG   | +0.001 [−0.005,+0.007] incl0 | −0.000 [−0.006,+0.005] incl0 | −0.000 [−0.006,+0.005] incl0 |

### Finding (across three datasets)
**Uniform-random exploration (S3) does NOT improve over greedy relevance
feedback (S2).** NO paraphrase in ANY dataset shows a positive advantage with a
CI excluding zero. The only CI-excludes-zero effects are NEGATIVE (Jigsaw q1/q2,
Civil q3). The predeclared consistency criterion for an exploration advantage
(≥2 paraphrases excluding zero positively in ≥2 datasets) is **not met**. This is
a consistent negative result for *uniform-random* exploration; it says nothing
about other exploration strategies.

Also: S3 acquired FEWER or equal positives than S2 everywhere (e.g. Jigsaw q1
185 vs 211), so the discovery-vs-quality trade-off (fewer positives, BETTER
proxy) is NOT demonstrated — S3 found fewer positives AND did not beat S2.

### Supporting acquisition-curve observations
- S2/S3 dramatically out-discover S0/S1 (Jigsaw: S2 ~210 positives @1000 vs S0 ~3).
- Difficulty varies by predicate: Jigsaw `threat` S2 AP ~0.42; Civil toxicity@0.3%
  much harder (prevalence-adj AP ~0.05, strongly paraphrase-dependent); 20NG
  easy (prevalence-adj AP ~0.70).
- S0 failure rates (Wilson 95%): Jigsaw 75%→0%, Civil 65%→0%, 20NG 35%→0% over
  budgets 100→1000 — consistent with binomial sampling at low expected counts.

Artifacts: results/step3b_study_{jigsaw,civil,20ng}/summary.json +
acquisition_histories.json; figures/step3b/{dataset}_s0_s2_s3.png.
Matched-composition controls + near-duplicate + hard-negative + subtype coverage
= Stage 3B-3 (pending).

### Part 8 interpretation corrections (applied here and in paper notes)
- The S3 result concerns **uniform-random exploration specifically**, not
  exploration in general. UPDATE (Dec-5): the cluster-bandit scheme (FAST-LTS,
  formerly sketched as a deferred "S4") is now implemented and run on all three
  datasets; it does NOT uniformly beat greedy (see the FAST-LTS section and
  `results/fastlts_eval/`). Other schemes (uncertainty, pure diversity) remain
  untested.
- We do NOT conclude "S3 is worse" from the earlier v1 seed-0-only intervals;
  conclusions use the v2 two-level bootstrap across all 10 seeds.
- Active sampling (S2/S3) reaching higher AP than the full-pool reference on
  some settings does NOT mean it "beats full supervision": the full-pool model
  already trains on EVERY pool positive; class-weighted LR on a random pool
  sample vs on a positive-concentrated acquired set are different training
  distributions. The full-pool AP is a REFERENCE, not an absolute ceiling.
- **Positive depletion at high budget:** at 0.3% prevalence the pool has few
  positives (Jigsaw ~310, Civil 215), so by budget 1000 S2 has acquired most of
  them (depletion fraction high); further exploitation yields negatives, which
  partly explains S2/S3 convergence near budget 1000.
- Observed **paraphrase sensitivity** (q1 vs q3 differ a lot on Civil/Jigsaw) is
  a property of these specific frozen queries + BGE, not a general claim about
  "query quality."
- All results are SIMULATED gold-label acquisition, NOT real LLM labeling.
- v1 and v2 Jigsaw findings both preserved with provenance (v1 archived + DEVIATION.md).

---

## Step 3B-3 — diagnostics (matched controls, near-dup, subtype, full-pool)

Computed from cached embeddings + committed acquisition histories (no re-run of
S0–S3, no re-embed). SIMULATED oracle. `results/step3b3_diagnostics/`.

### Near-duplicate sensitivity — Jigsaw (test rows with cos ≥ 0.99 to any pool row)
- 716 / 55,757 test rows (1.28%) are near-duplicates; their positive prevalence
  (0.14%) is LOWER than overall (0.29%).
- S2 q3 @1000 AP: full test **0.423** vs excluding near-dups **0.426** — no
  material inflation from near-duplicate contamination. (Embedding similarity is
  an APPROXIMATE near-dup proxy, not proof of textual duplication.)

### 20 Newsgroups subtype coverage (among acquired positives, S2/S3 @1000)
- Every run covers all **4/4** positive subclasses (mean coverage 1.00). The
  feedback samplers discover diverse positives, not a single subtype.

### Full-pool LR REFERENCE (not a ceiling) + C sensitivity
| dataset | C=0.25 | C=1.0 | C=4.0 | metric |
|---|---|---|---|---|
| Jigsaw | 0.393 | 0.390 | 0.392 | AP |
| Civil | 0.049 | 0.045 | 0.039 | prevalence-adj AP @0.3% |
| 20NG | 0.665 | 0.690 | 0.703 | prevalence-adj AP @1% |
Results are robust to regularization. Reminder: the full-pool model trains on
EVERY pool positive; it is a reference, not an absolute performance ceiling.

### Matched-composition controls (200 draws/run; CRN keyed on dataset,method,budget,k,m)
S2 @1000 sampler percentile within its matched-(k,m) random control distribution,
selection effect, and pos-fixed/neg-fixed diagnostics:

| dataset | query | percentile | selection effect | pos_fixed | neg_fixed |
|---|---|---|---|---|---|
| Jigsaw | q1 | 1.00 | +0.125 | 0.313 | 0.308 |
| Jigsaw | q2 | 1.00 | +0.121 | 0.304 | 0.295 |
| Jigsaw | q3 | 1.00 | +0.131 | 0.302 | 0.168 |
| Civil | q1 | 0.00 | −0.218 | 0.151 | 0.099 |
| Civil | q2 | 0.00 | −0.250 | 0.322 | 0.088 |
| Civil | q3 | 0.00 | −0.255 | 0.326 | 0.085 |
| 20NG | q1 | 0.00 | −0.240 | 0.932 | 0.938 |
| 20NG | q2 | 0.00 | −0.240 | 0.932 | 0.937 |
| 20NG | q3 | 0.00 | −0.239 | 0.932 | 0.938 |

**Descriptive (NOT causal) reading:**
- On **Jigsaw**, greedy's acquired set beats ALL composition-matched random sets
  (percentile 1.0): its specific positives AND negatives both help.
- On **Civil and 20NG**, greedy's acquired set is WORSE than a random set with
  the same (k positives, m negatives) (percentile 0.0, selection effect strongly
  negative). The pos-fixed vs neg-fixed split is diagnostic: on Civil, keeping
  the query-selected POSITIVES + random negatives (pos_fixed 0.32) ≫ random
  positives + query-selected NEGATIVES (neg_fixed 0.09). So the query-selected
  **negatives** are the problem — greedy acquires redundant, non-representative
  (easy, high-similarity) negatives that give the LR proxy a worse decision
  boundary than random negatives would. Positive and negative selection
  INTERACT; effects are not additively separable, and this is a descriptive
  decomposition on these datasets/embeddings, not a proven causal mechanism.

This explains why S2 (and S3) do not beat full-pool-style random composition on
the easier/denser-negative datasets, and complements the S3−S2 null result.

---

## Final corrections (P0) — supersede earlier Step 3B analyses

Code corrected + committed (`1ddc490`) BEFORE official reruns; studies rerun from
the clean tree on existing embedding caches. Acquisition histories unchanged.

### P0.1 — ITT fallback uses the REPORTED metric's base rate
Earlier ITT used the **test** prevalence as the single-class-failure fallback for
ALL datasets. Wrong for prevalence-adjusted AP (Civil/20NG), whose random-ranking
reference is the **target** prevalence. Corrected (`fallback_ap`): Jigsaw→test
prev; Civil→0.003; 20NG→0.01. Verified against actual records:
- Civil S0 ITT @100 = **0.00398**, @250 = **0.00475** (match expected).
- 20NG S0 ITT @100 = **0.17963** (was 0.2496 with the bug).
- Civil q1 @250 S3−S2 = **−0.00246** (the previously reported +0.074 was the bug).
Only failure/low-budget cells change; the **budget-1000 primary bootstrap table
is UNCHANGED** (it uses trained-model scores, not fallbacks) — reruns confirm
identical S3−S2 @1000 for all 9 cells.

### P0.2 — matched-control METRIC PARITY (invalidates earlier Civil/20NG controls)
Earlier matched controls evaluated Civil/20NG CONTROL models with ordinary AP
while the actual sampler used prevalence-adjusted AP — a metric mismatch that
produced spurious percentile=0.0 / "greedy acquires harmful negatives"
conclusions. **Those Step-3B-3 Civil/20NG selection-effect conclusions are
INVALIDATED and withdrawn.** Corrected (same `metric_fn` on sampler + all
controls), the picture REVERSES:

| dataset | S2 q1 pct | S2 q2 pct | S2 q3 pct | S3 mean pct (per q) |
|---|---|---|---|---|
| Jigsaw | 1.00 (sel +0.125) | 1.00 (+0.118) | 1.00 (+0.129) | q1/q2/q3 = 1.00 |
| Civil  | 0.025 (−0.006) | 1.00 (+0.021) | 1.00 (+0.027) | q1 0.03, q2 0.84, q3 0.82 |
| 20NG   | 1.00 (+0.061) | 1.00 (+0.061) | 1.00 (+0.061) | q1/q2/q3 = 1.00 |

Corrected reading (DESCRIPTIVE, interactions, not causal): greedy's acquired
composition generally lands at or ABOVE its matched-random control distribution
(positive selection effect) — i.e. greedy selection tends to HELP, not hurt. The
only weak cell is Civil q1 (a poorly-matched query). The pos-fixed vs neg-fixed
split still shows positive selection contributes more than negative selection on
Civil, but both are now on one metric and the percentile is valid.

### P0.3 — matched-control reproducibility
CRN seed = SHA-256 of (dataset, setting, budget, k, m) — NOT Python `hash()`,
NOT method/acquisition-seed. Verified: a FRESH process reproduces identical
control draws (`np.allclose == True`). Raw draw arrays (matched, pos-fixed,
neg-fixed) + SEM + counts preserved in
`results/step3b3_diagnostics/matched_controls_raw_draws.json`.

### P0.4 — coverage
Matched controls now cover ALL 3 S2 variants + ALL 10 S3 seeds × 3 variants ×
3 datasets @ budget 1000 (33 runs/dataset), 200 draws each; k=0 runs recorded as
no-model (no fabricated percentile).

---

## Workstream A — FAST-LTS vs S0–S3 (three datasets, identical conditions)

**SIMULATED GOLD-LABEL ACQUISITION — NOT LLM LABELING.** FAST-LTS (query-seeded
k-means[50] + Thompson-sampling cluster bandit + LR proxy, D-040), 3 datasets ×
3 frozen paraphrases × 10 seeds, same frozen BGE embeddings / test / LR / budgets
/ reconciliation as S0–S3. k-means cached predicate-independent.

### Mean AP @ budget 1000 (positives found), per paraphrase
| dataset | paraphrase | S2 | S3 | FAST-LTS |
|---|---|---|---|---|
| jigsaw | q1 | 0.417 (211) | 0.401 (185) | 0.403 (181) |
| jigsaw | q2 | 0.412 (207) | 0.399 (184) | 0.402 (171) |
| jigsaw | q3 | 0.423 (223) | 0.417 (212) | 0.405 (192) |
| civil  | q1 | 0.006 (10) | 0.006 (8) | 0.006 (7) |
| civil  | q2 | 0.042 (27) | 0.034 (24) | **0.056 (32)** |
| civil  | q3 | 0.050 (32) | 0.033 (20) | **0.055 (34)** |
| 20ng   | q1 | 0.700 (88) | 0.701 (87) | 0.680 (87) |
| 20ng   | q2 | 0.700 (88) | 0.700 (87) | 0.677 (87) |
| 20ng   | q3 | 0.700 (88) | 0.700 (87) | 0.678 (87) |

### Finding (CORRECTED Dec-5 after the audit — supersedes the wording above)
The earlier "best on the hardest setting (Civil)" / "matches S3 on Jigsaw" /
"cluster diversity pays off" statements are **WITHDRAWN** as unsupported. With a
paired two-level bootstrap (`results/fastlts_eval/`), at budget 1000:
- **Jigsaw:** FAST-LTS is BELOW S2 in POINT ESTIMATE for all three paraphrases
  (ΔAP −0.014 / −0.010 / −0.017), but under the paired two-level bootstrap only
  q3's CI excludes 0 ([−0.035, −0.001]); q1/q2 CIs include 0. On F1_π, only q2
  excludes 0 (−0.049). vs S3 the AP differences are null for all paraphrases
  (CIs include 0). So FAST-LTS is at best no better than greedy on Jigsaw and
  significantly worse in one paraphrase; it does NOT "match or beat S3" and
  finds ~30–36 fewer positives.
- **20NG:** FAST-LTS is BELOW S2 and S3 (ΔAP ≈ −0.020…−0.023, CIs exclude 0).
- **Civil (0.3%):** FAST-LTS exceeds S2 for ONE of three paraphrases (q2:
  ΔAP +0.0145, CI [+0.005,+0.022]); q1 ≈ 0; q3 +0.006 with CI INCLUDING 0. Not a
  general "best on Civil"; neither sampler gives a usable filter (F1_π ≈ 0.09, so
  Civil is H2-INELIGIBLE under the 0.25 floor).
- **Diversity (CORRECTED Dec-5 — exact pool-based measure):** the old
  "equal-yield tie" was an artifact of a Monte-Carlo rarefaction to a common
  depth set by S0's tiny yield (m=1,1,2,7 at 100/250/500/1000), which forced
  every method to tie. Replaced by the exact pool-based, item-level,
  overlap-aware expectation C(N−n_j,m)/C(N,m) at each run's OWN yield
  (`src/evaluation/diversity.py`). Recomputed 20NG (N=95 pool positives, 4
  kinds): kinds saturate by budget 250, so obs−exp→0 for all adaptive methods;
  the only discriminating budget is 100, where FAST-LTS obs−exp = −0.63 vs S2
  −0.67, S3 −0.57 — i.e. FAST-LTS is slightly BELOW a pool-random draw of its own
  yield and comparable to greedy. **No demonstrated diversity advantage on
  20NG.** 20NG is a weak diversity test (4 kinds); the confirmatory test is CUAD.
- **Feedback granularity:** FAST-LTS updates its bandit per label (~1000
  sequential decisions); S2 updates per batch (~40). Stated in all comparisons.
These FAST-LTS oracle runs are **EXPLORATORY** (parameters set + runs made before
the H2 freeze; see docs/PREREGISTRATION.md). NOT a claim vs published LTS.
Artifacts: `results/step3b_study_*/summary.json` (`FAST_LTS`) +
`results/fastlts_eval/` (CIs, F1_π, 20NG diversity, component timings).

### Component timings C1–C4, C6 (audit §6) — Dec-5, timing-only rerun
`scripts/run_timing.py` → `results/fastlts_eval/timings/{jigsaw,civil,20ng}.json`.
Records each FAST-LTS cost component SEPARATELY instead of the single
`run_time_s` total: C1 embedding + k-means clustering (amortised ONCE per
dataset, cached — load time recorded; cold build = 30.8 rows/s embed + k-means),
C2 query setup, C3 selection (Thompson bandit), C4 retraining, C6 inference.
C5 (paid LLM teacher call) is N/A under the simulated gold oracle. The timed
rerun re-walks the COMMITTED FAST-LTS acquisition trajectory and asserts it is
bit-identical for every (dataset, paraphrase, seed) measured
(`all_trajectories_match_committed = true` for all three), so instrumentation
does not change acquisition behavior. Per-paraphrase means @1000 (seconds):
selection (C3) dominates (~0.38 20NG / ~3.7 civil / ~5.5 jigsaw); retraining
(C4) is ~0.1 s/run (milliseconds/batch — the "fast" in FAST-LTS); inference (C6)
~0.15–2.2 s; C1 cached-load ~0.04–0.37 s.

### Jigsaw FAST-LTS paired bootstrap completed (Dec-5)
`results/fastlts_eval/jigsaw/bootstrap.json` (2000 resamples @1000; 500 at
100/250/500). FAST-LTS − S2 AP @1000: q1 −0.0141 [−0.031,+0.001], q2 −0.0104
[−0.031,+0.009], q3 −0.0174 [−0.035,−0.001]* — only q3 excludes 0. FAST-LTS − S3
AP: all CIs include 0 (null). F1_π: q2 vs S2 −0.049 [−0.090,−0.008]* (worse);
others include 0. Interpretation: on Jigsaw FAST-LTS is at best no better than
greedy and worse in one paraphrase — it does NOT match/beat S2 or S3.

Workstreams B (real LLM), C (Chung reproduction), D (CUAD) are GATED on
authorization — see docs/IMPLEMENTATION_PLAN.md and docs/PREREGISTRATION.md. None
executed.


## Phase 0 freeze — confirmatory pre-registration committed (Dec-5, Final Checkpoint)

The confirmatory protocol was frozen and committed **before** the CUAD download
and before any teacher/Google call. Provenance for every confirmatory result:

- **Commit:** `45945f477709506f6986d317e387a89ebe588c3d` (branch `main`,
  message "Phase 0 (Dec-5 Final Checkpoint): correct & freeze …").
- **`docs/PREREGISTRATION.md`** — SHA-256
  `44bd93dcb835857c28858649e3bd5ca0ffe46360c2990c7769d8d90c947dab96`
  (git blob `1d6cf5d475a210810db8e15cb4388ff930b69748`).
- **`configs/queries_cuad_restrictive.yaml`** — SHA-256
  `da9366848b846b5a13a5d8b904ef0983698d265adec660e8fbafa5c0cda15d19`
  (git blob `364bbcd8408f1319d76c165924fc0df4c172d44c`).

Every CUAD / teacher / Chung confirmatory result MUST reference this commit and
these two hashes. The pre-registration does NOT retroactively preregister the
exploratory Jigsaw/Civil/20NG FAST-LTS oracle runs.

### Archive provenance correction (Phase 0 step 1)
`results/archive_2026-11-30/*_summary_1ddc490.json` previously held the
pre-correction commit `15884ab` run (buggy ITT; Civil S0 ITT@100 = 0.0539,
`itt_fallback_ap=null`). Renamed to `*_summary_15884ab_preP0.json` (superseded,
do-not-cite); the TRUE corrected `1ddc490` summaries (internal provenance
`1ddc490`, Civil S0 ITT@100 = **0.003981**, 20NG @100 = 0.179625, fallback set)
were restored from the `872113c` tree (which committed the run generated at
`1ddc490`). Histories were byte-identical and unchanged. See
`results/archive_2026-11-30/README.md`.

### Diversity measurement correction (Phase 0 step 4)
The Monte-Carlo `rarefaction_expected_kinds` was removed and replaced by the
exact pool-based, item-level, overlap-aware expectation in
`src/evaluation/diversity.py` (`P(kind j missed)=C(N-n_j,m)/C(N,m)`). Recomputed
20NG (N=95 pool positives, 4 kinds): mean normalised coverage over budgets
S0 0.600 / S1 1.000 / S2 0.958 / S3 0.965 / FAST-LTS 0.960; mean obs−exp
S0 −0.025 / S1 +0.002 / S2 −0.167 / S3 −0.142 / FAST-LTS −0.158. Kinds saturate
by budget 250; the only discriminating checkpoint is 100 (FAST-LTS obs−exp −0.63
vs S2 −0.67, S3 −0.57). **No demonstrated diversity advantage on 20NG.** The
confirmatory diversity test is CUAD.


## Phase 1 — CUAD confirmatory study + Chung ablation + comparative timing (Dec-5/6)

All under the frozen pre-registration (commit `45945f47`); SIMULATED gold oracle,
no API calls.

### CUAD oracle study (`results/cuad/`)
Source: official CUAD v1 (Atticus Project, CC BY 4.0), `CUAD_v1.json` SQuAD
release. Loader `src/data/cuad.py`.

> **⚠️ SUPERSEDED AND INVALID (Dec-6 review).** The numbers in this block
> (pool positives 408, No-Solicit 118, "median S2 F1_π 0.2525 → ELIGIBLE",
> "H2 FAIL 0/3") were computed on MISLABELLED data (the loader counted the
> Competitive Restriction Exception spans as No-Solicit Of Customers) AND at the
> wrong (test) prevalence. They are **WITHDRAWN**. See the corrected v2 record
> below and `results/cuad/INVALID.md`. The original text is kept struck-through
> for provenance only.

~~Read-only checks: pool 17,121 passages (union prev 0.0238), test 7,977 (0.0287);
408 pool positive items; per-kind pool counts Non-Compete 153, Exclusivity 227,
No-Solicit Of Customers 118. Discovery@1000: S2 235.7, FAST-LTS 208.0, S3 206.4.
Eligibility: median S2 F1_π@1000 = 0.2525 ≥ 0.25 → ELIGIBLE. H2 verdict: n_pass
0/3 → OVERALL H2 FALSE.~~ **(all withdrawn — invalid labels + wrong prevalence)**

### CUAD confirmatory study v2 — CORRECTED (`results/cuad_v2/`), Dec-6
Two bugs fixed: (1) category labels now use **exact CUAD question-id-suffix**
matching (`qa["id"].split("__")[-1]`), so "Competitive Restriction Exception"
maps to **no** kind; (2) F1_π computed at the frozen **pool** (deployment)
prevalence, not test prevalence. Passages, contract split and cached embeddings
are unchanged.

Corrected label counts (verified against the review's expected values):
pool union **384** positives (was 408), test union **218** (was 229); per-kind
pool Non-Compete **153**, Exclusivity **227**, No-Solicit Of Customers **36**
(was 118). All kinds still ≥20 pool positives. Pool prevalence 0.02243, test
0.02733. No contract leakage.

Methods under the oracle: S0×20, S1×3, S2×3, S3×10×3, FAST-LTS×10×3, budgets
100/250/500/1000. Discovery@1000: S2 **220.0** positives, S3 195.6, FAST-LTS
192.9, S1 63.3, S0 22.9 (S2 greedy finds the most).

**Eligibility (S2 FIRST, at the frozen POOL prevalence):** median S2 F1_π@1000
across 3 paraphrases = **0.2337 < 0.25 → INELIGIBLE**.

**VERDICT: H2 NOT TESTED — INELIGIBLE** (the pre-registered outcome on the data
as run). Descriptive only (H2 not tested): FAST-LTS's F1_π is indistinguishable
from S2 (all CIs include 0); S2/S3 reach mean normalised kind coverage 1.0, so
the diversity-superiority half of H2 is unachievable by construction (an endpoint
ceiling, flagged in the pre-registration). Both F1 conventions are reported
separately (F1_π at pool prev AND natural-test F1). Per-kind discovery curves are
in `results/cuad_v2/summary.json`. No superiority/inferiority claim is drawn from
a ceiling-bound endpoint.

### Chung gold-label ablation (arm B; `results/chung_anchor_civil/`)
Relabeled explicitly as **"gold-label ablation, not a replication"** (upper
bound: proxy trained on GOLD not LLM labels). Macro-F1 0.6165 / 0.6204 / 0.6220 at
budgets 200/500/1000 on natural-prevalence Civil. The LLM-label protocol
replication (arm A) and the ABSOLUTE-τ criterion (lower 95% of proxy−LLM macro-F1
> −0.10) remain GATED on Google (Gemini/Gecko) authorization and were NOT run.

### Comparative timing (`results/fastlts_eval/timings/compare_jigsaw.json`)
IMPLEMENTATION-SPECIFIC measurement (this codebase, one machine, Jigsaw). S0/S1/
S2/S3/FAST-LTS, 5 reps (same seed → timing noise, not seed variation), budget
1000 (40 rounds). Per-round overhead: S0 0.1 ms, S2 156 ms, S3 163 ms,
**FAST-LTS 220 ms median / 254 ms worst ≈ 1.41× S2** (S1 is one-shot, so its
per-round number is omitted). Selection dominates both (Python set/dict
bookkeeping as much as algorithmic cost), so this is an implementation ratio, not
an intrinsic one; C4 retrain (~0.13 s) and C6 per-round pool scoring (~0.74 s)
match S2/S3.
C1 (one-time, shared): cold k-means(50) fit = **96.3 s MEASURED**. Pool-only
embedding build ≈ **3362 s is an ESTIMATE** (103,550 rows ÷ 30.8 rows/s); the
logged full-table build (159K rows) was ~86 min. NOT yet measured: final
full-table proxy inference (C6 here is per-round pool scoring, not final
inference) and real per-label teacher latency (C5, zero under the oracle).

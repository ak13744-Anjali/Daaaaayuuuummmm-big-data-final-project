# Results package — Project 6B (paper-ready, pre-paper)

SIMULATED GOLD-LABEL ACQUISITION — NOT LLM labeling. Generated from saved result JSON by `scripts/make_results_package.py` (no reruns).

## 1. Datasets

| dataset | source@rev | predicate | pool N (prev) | test N (prev) | metric |
|---|---|---|---|---|---|
| jigsaw | hf@d72c9a21 | threat | 103550 (0.0030) | 55757 (0.0029) | average_precision |
| civil | google/civil_comments@f2970eb3 | toxicity_ge_0.5 | 71653 (0.0030) | 41806 (0.0799) | prevalence_adjusted_ap |
| 20ng | sklearn.datasets.fetch_20newsgroups@local | rec_autos_moto_baseball_hockey | 9467 (0.0100) | 6388 (0.2099) | prevalence_adjusted_ap |

## 2. S0–S3 by budget (ITT AP; S0 over 20 seeds, S3 mean over 10 seeds)

### jigsaw (average_precision; ITT fallback = 0.0029)

| budget | S0 ITT (fail%) | S1 best | S2 best | S3 best (mean) |
|---|---|---|---|---|
| 100 | 0.0266 (75%) | 0.0916 | 0.2662 | 0.1947 |
| 250 | 0.0427 (50%) | 0.2587 | 0.3567 | 0.3274 |
| 500 | 0.0897 (15%) | 0.2534 | 0.4007 | 0.3937 |
| 1000 | 0.1409 (0%) | 0.2895 | 0.4226 | 0.4169 |

### civil (prevalence_adjusted_ap; ITT fallback = 0.0030)

| budget | S0 ITT (fail%) | S1 best | S2 best | S3 best (mean) |
|---|---|---|---|---|
| 100 | 0.0040 (65%) | 0.0055 | 0.0054 | 0.0059 |
| 250 | 0.0048 (35%) | 0.0056 | 0.0058 | 0.0081 |
| 500 | 0.0054 (15%) | 0.0061 | 0.0145 | 0.0135 |
| 1000 | 0.0070 (0%) | 0.0080 | 0.0497 | 0.0344 |

### 20ng (prevalence_adjusted_ap; ITT fallback = 0.0100)

| budget | S0 ITT (fail%) | S1 best | S2 best | S3 best (mean) |
|---|---|---|---|---|
| 100 | 0.1796 (35%) | 0.6274 | 0.5685 | 0.5167 |
| 250 | 0.3085 (10%) | 0.6400 | 0.7103 | 0.7098 |
| 500 | 0.3766 (0%) | 0.6557 | 0.7074 | 0.7069 |
| 1000 | 0.5286 (0%) | 0.6499 | 0.7002 | 0.7012 |

## 3. PRIMARY: S3 − S2 ITT AP @ budget 1000 (two-level bootstrap 95% CI)

| dataset | paraphrase | S2 (pos) | S3 mean (pos) | Δ | 95% CI | excl 0 |
|---|---|---|---|---|---|---|
| jigsaw | q1_plain | 0.4168 (p211) | 0.4013 (p185) | -0.0155 | [-0.0287,-0.0042] | YES |
| jigsaw | q2_intent | 0.4121 (p207) | 0.3987 (p184) | -0.0134 | [-0.0251,-0.0027] | YES |
| jigsaw | q3_direct | 0.4226 (p223) | 0.4169 (p212) | -0.0057 | [-0.0142,+0.0026] | no |
| civil | q1_plain | 0.0062 (p10) | 0.0062 (p8) | -0.0001 | [-0.0014,+0.0007] | no |
| civil | q2_hostile | 0.0416 (p27) | 0.0344 (p24) | -0.0072 | [-0.0188,+0.0010] | no |
| civil | q3_attack | 0.0497 (p32) | 0.0329 (p20) | -0.0168 | [-0.0310,-0.0054] | YES |
| 20ng | q1_plain | 0.6999 (p88) | 0.7012 (p87) | +0.0013 | [-0.0046,+0.0071] | no |
| 20ng | q2_hobby | 0.6998 (p88) | 0.6996 (p87) | -0.0002 | [-0.0059,+0.0047] | no |
| 20ng | q3_fan | 0.7002 (p88) | 0.7000 (p87) | -0.0001 | [-0.0062,+0.0052] | no |

**3/9 comparisons have a CI excluding zero; all are negative (favor greedy S2). The predeclared cross-dataset consistency criterion (positive advantage, ≥2 paraphrases excluding zero in ≥2 datasets) is met in NEITHER direction. These results do not establish equivalence.**

## 3b. FAST-LTS vs S2 and S3 @ budget 1000 (paired two-level bootstrap, AP/AP_pi)

Statistic = mean_seed(FAST-LTS) − method; 2000 shared stratified paired test resamples. FAST-LTS updates its bandit PER LABEL (~1000 sequential decisions) while S2 updates PER BATCH (~40) — a feedback-granularity difference stated in every comparison.

| dataset | paraphrase | ΔAP vs S2 [95% CI] | ΔAP vs S3 [95% CI] |
|---|---|---|---|
| jigsaw | q1_plain | -0.0141 [-0.0308,+0.0012] | +0.0014 [-0.0123,+0.0155] |
| jigsaw | q2_intent | -0.0104 [-0.0306,+0.0088] | +0.0030 [-0.0130,+0.0198] |
| jigsaw | q3_direct | -0.0174 [-0.0354,-0.0013] * | -0.0116 [-0.0247,+0.0007] |
| civil | q1_plain | +0.0000 [-0.0016,+0.0012] | +0.0001 [-0.0011,+0.0014] |
| civil | q2_hostile | +0.0145 [+0.0054,+0.0221] * | +0.0217 [+0.0126,+0.0316] * |
| civil | q3_attack | +0.0057 [-0.0035,+0.0135] | +0.0225 [+0.0108,+0.0350] * |
| 20ng | q1_plain | -0.0203 [-0.0309,-0.0080] * | -0.0217 [-0.0336,-0.0077] * |
| 20ng | q2_hobby | -0.0229 [-0.0339,-0.0095] * | -0.0227 [-0.0348,-0.0087] * |
| 20ng | q3_fan | -0.0222 [-0.0332,-0.0088] * | -0.0221 [-0.0342,-0.0081] * |

`*` = 95% CI excludes zero. Descriptive summary (per the Dec-5 audit): FAST-LTS (query-seeded k-means + Thompson-sampling cluster bandit + LR proxy) does NOT uniformly beat greedy. On **Jigsaw** its point estimate is below S2 in all three paraphrases but only q3's CI excludes zero (q1/q2 include zero), and vs S3 the AP differences are null; on **20NG** it is below S2/S3 in every paraphrase (CIs exclude zero). On **Civil (0.3%)** FAST-LTS exceeds S2 for one paraphrase (q2, CI excludes zero), with no significant difference for q1/q3 — this does NOT support a general 'best on Civil' claim, and neither sampler yields a usable filter there (F1_pi ≈ 0.09). No diversity mechanism is claimed from AP; see §4b for the yield-adjusted diversity measurement. These FAST-LTS oracle runs are EXPLORATORY (parameters set, and runs made, before the H2 freeze; see docs/PREREGISTRATION.md). No claim that FAST-LTS beats published LTS (different data/model/protocol).

## 4. Matched-composition controls (S2; metric parity; 200 draws; CRN=SHA-256)

| dataset | paraphrase | percentile | selection effect | pos_fixed | neg_fixed |
|---|---|---|---|---|---|
| jigsaw | q1_plain | 1.000 | 0.1249 | 0.3120 | 0.3076 |
| jigsaw | q2_intent | 1.000 | 0.1184 | 0.3064 | 0.2928 |
| jigsaw | q3_direct | 1.000 | 0.1293 | 0.3021 | 0.1731 |
| civil | q1_plain | 0.025 | -0.0065 | 0.0064 | 0.0041 |
| civil | q2_hostile | 1.000 | 0.0212 | 0.0371 | 0.0034 |
| civil | q3_attack | 1.000 | 0.0270 | 0.0388 | 0.0033 |
| 20ng | q1_plain | 1.000 | 0.0608 | 0.5976 | 0.7175 |
| 20ng | q2_hobby | 1.000 | 0.0607 | 0.5976 | 0.7170 |
| 20ng | q3_fan | 1.000 | 0.0611 | 0.5976 | 0.7177 |

Descriptive only (positive/negative selection interact; not causal). Corrected from the withdrawn metric-mismatch version.

## 4b. 20NG positive-kind diversity (exact pool-based, item-level, overlap-aware)

Pool has **95 positive items** across **4 kinds** ({'rec.autos': 31, 'rec.motorcycles': 17, 'rec.sport.baseball': 20, 'rec.sport.hockey': 27}). Normalised coverage = distinct kinds covered / total kinds. The pool expectation at a run's own positive yield m uses P(kind j missed)=C(N-n_j,m)/C(N,m); **obs-exp** is observed distinct kinds minus that expectation (>0 = more diverse than a random draw of equal yield). Primary endpoint = mean normalised coverage over 100/250/500/1000.

| method | mean norm. coverage (over budgets) | mean obs-exp (over budgets) | norm.cov@100 | obs-exp@100 | eff. #kinds@1000 |
|---|---|---|---|---|---|
| S0 | 0.600 | -0.025 | 0.263 | +0.047 | 3.27 |
| S1 | 1.000 | 0.002 | 1.000 | +0.006 | 3.81 |
| S2 | 0.958 | -0.167 | 0.833 | -0.667 | 3.91 |
| S3 | 0.965 | -0.142 | 0.858 | -0.567 | 3.89 |
| FAST_LTS | 0.960 | -0.158 | 0.842 | -0.630 | 3.92 |

20NG has only 4 kinds and they **saturate by budget 250** (every adaptive method then covers all 4, so obs-exp -> 0). The only discriminating checkpoint is budget 100, where FAST-LTS (obs-exp = -0.63) is close to S2 (-0.67) and S3 (-0.57) and below a pool-random draw of its own yield. **There is no demonstrated diversity advantage for FAST-LTS on 20NG** (if anything its equal-yield coverage is marginally below random). 20NG is a weak diversity test; the confirmatory diversity test is CUAD (3 kinds, multi-label passages), per docs/PREREGISTRATION.md §5-DIV.

## 4c. FAST-LTS component timings @1000 (seconds; audit §6)

Per-component wall time from a TIMING-ONLY rerun (`scripts/run_timing.py`) that re-walks the committed FAST-LTS trajectory and verifies it is bit-identical (so timing does not change acquisition). C1 = embedding + k-means clustering, amortised ONCE per dataset and cached (load time shown; cold-build embed cost is the 30.8 rows/s throughput). C2 = query setup, C3 = selection (Thompson bandit), C4 = retraining, C6 = inference. C5 (paid LLM teacher call) is N/A under the simulated gold oracle.

| dataset | C1 embed+cluster (load) | C2 query | C3 select | C4 retrain | C6 infer | traj matches |
|---|---|---|---|---|---|---|
| 20ng | 0.042 | 0.021 | 0.376 | 0.100 | 0.155 | YES |
| civil | 0.275 | 0.407 | 3.723 | 0.143 | 1.481 | YES |
| jigsaw | 0.373 | 0.382 | 5.472 | 0.129 | 2.167 | YES |

C2–C6 are per-paraphrase means (seed 0, budget 1000). Selection (C3) dominates the per-acquisition compute; retraining (C4) is milliseconds per batch (the 'fast' in FAST-LTS). Embedding (C1) is a one-time cached cost, not per-run.

## 4d. Comparative timing — jigsaw (5 reps, budget 1000, 40 rounds)

Implementation-specific measurement (this codebase, one machine, Jigsaw). Per-round overhead = total acquire time / rounds; the 5 reps repeat the same seed, so they capture timing noise, not seed variation. S1 is one-shot, so its per-round number is omitted. C5 (paid LLM / per-label teacher latency) is N/A under the oracle; final full-table inference is not yet measured.

**C1 (one-time, shared): cold k-means fit = 96.3s (MEASURED). Pool-only embedding build ≈ 3362s is an ESTIMATE (103550 rows ÷ 30.8 rows/s); the logged full-table build (159K rows) was ~86 min.**

| method | total median (s) | per-round median (ms) | per-round worst (ms) | C4 retrain (s) | C6 per-round scoring (s) |
|---|---|---|---|---|---|
| S0 | 0.006 | 0.1 | 0.2 | 0.000 | 0.000 |
| S1 (one-shot) | 0.420 | — | — | 0.000 | 0.000 |
| S2 | 6.240 | 156.0 | 159.2 | 0.126 | 0.755 |
| S3 | 6.511 | 162.8 | 175.4 | 0.114 | 0.684 |
| FAST_LTS | 8.817 | 220.4 | 253.8 | 0.133 | 0.736 |

In THIS implementation FAST-LTS's per-round overhead is **1.41× S2's** (220 vs 156 ms/round). Selection dominates both (Python set/dict bookkeeping more than algorithmic cost), so this is an implementation ratio, not an intrinsic one; retrain (C4) and per-round scoring (C6) match S2/S3.

## 5. Positive discovery & depletion (@1000)

| dataset | S2 positives | pool positives | depletion |
|---|---|---|---|
| jigsaw | 211 | 306 | 0.690 |
| civil | 10 | 215 | 0.047 |
| 20ng | 88 | 95 | 0.926 |

## 6. Near-duplicate sensitivity (Jigsaw, cosine ≥ 0.99)

- 716/55757 test rows (1.28%) near a pool row; their positive prevalence 0.0014 vs overall 0.0029.
- S2 q3 AP full 0.4226 vs excluding near-dups 0.4260 — no material inflation.

## 7. Chung gold-label ABLATION (arm B; NOT a replication)

Proxy trained on **GOLD** labels on natural-prevalence Civil — an UPPER BOUND, not Chung's protocol (which trains on LLM labels). The LLM-label protocol replication (arm A) and the absolute-τ criterion (lower 95% of proxy−LLM macro-F1 > −0.10) are GATED on Google authorization and NOT run here.

| budget | positives | macro-F1 | AP | fail% |
|---|---|---|---|---|
| 200 | 15.6 | 0.616 | 0.261 | 0 |
| 500 | 42.4 | 0.620 | 0.318 | 0 |
| 1000 | 86.0 | 0.622 | 0.358 | 0 |

Differences from Chung et al.: data = Civil Comments subsample (not a Chung benchmark); labels = GOLD human toxicity≥0.5 (NOT a Gemini teacher — this is the ablation); model = BGE-small + LR (not Gecko); split/eval = our fixed 65/35 id-split, macro-F1 + AP @0.5. This is explicitly an **ablation, not a reproduction**.

## 7b. CUAD confirmatory study v2 (frozen pre-registration; commit 45945f47)

CORRECTED (Dec-6 review): category labels now use exact CUAD question-id-suffix matching (Competitive Restriction Exception maps to NO kind), and F1_π is computed at the frozen **pool** (deployment) prevalence. Supersedes `results/cuad/` (INVALID).

Predicate = CUAD competitive-restriction family (3 kinds: Non-Compete, Exclusivity, No-Solicit Of Customers); passages ≤256 BGE tokens on sentence boundaries, positive iff char-overlap with an expert span; split BY CONTRACT. Pool prevalence 0.02243 (384 positive items; per-kind {'Non-Compete': 153, 'Exclusivity': 227, 'No-Solicit Of Customers': 36}), test prevalence 0.02733.

**Eligibility (S2 FIRST, at the frozen POOL prevalence):** median S2 F1_π@1000 across 3 paraphrases = 0.2337 vs floor 0.25 → **INELIGIBLE**.

**VERDICT: H2 NOT TESTED — INELIGIBLE (median S2 F1_pi@1000 0.2337 < 0.25 at pool prevalence).**

**Discovery @1000 (mean positives | AP | F1_π at pool prev | F1 at test prev):**

| method | positives | AP | F1_π (pool) | F1 (test prev) | mean norm. coverage |
|---|---|---|---|---|---|
| S0 | 22.9 | 0.167 | 0.202 | 0.228 | 0.842 |
| S1 | 63.3 | 0.107 | 0.101 | 0.120 | 0.972 |
| S2 | 220.0 | 0.283 | 0.235 | 0.242 | 1.000 |
| S3 | 195.6 | 0.270 | 0.259 | 0.270 | 1.000 |
| FAST_LTS | 192.9 | 0.268 | 0.250 | 0.260 | 0.975 |

**Diversity (descriptive; H2 not tested).** S2 and S3 reach mean normalised coverage 1.0 — the superiority half of H2 (Δ coverage > 0) is **unachievable by construction** (an endpoint ceiling, flagged in the pre-registration note), so no diversity verdict is drawn. Per-paraphrase descriptive Δ(FAST-LTS−S2):

| paraphrase | Δ mean norm. coverage [95% CI] | ΔF1_π@1000 (pool) [95% CI] |
|---|---|---|
| q1_plain | +0.0000 [+0.0000,+0.0000] | +0.0233 [-0.0164,+0.0634] |
| q2_scope | -0.0417 [-0.0667,-0.0167] | +0.0176 [-0.0218,+0.0589] |
| q3_legal | -0.0333 [-0.0583,-0.0083] | +0.0053 [-0.0345,+0.0483] |

Because CUAD is **ineligible**, H2 is NOT tested; these deltas are descriptive only and support no superiority/inferiority claim. FAST-LTS's F1_π is statistically indistinguishable from S2 (all CIs include 0). The earlier `results/cuad/` 'eligible / H2 FAIL 0/3' statements were computed on mislabelled data at the wrong prevalence and are WITHDRAWN.

Per-kind discovery curves are in `results/cuad_v2/summary.json` (`per_kind_discovery_curves`), exploratory.

## 8. Full-pool LR REFERENCE (not a ceiling) + C sensitivity

| dataset | C=0.25 | C=1.0 | C=4.0 |
|---|---|---|---|
| jigsaw | 0.393 | 0.390 | 0.392 |
| civil | 0.049 | 0.045 | 0.039 |
| 20ng | 0.665 | 0.690 | 0.703 |

20NG subtype coverage (acquired positives): all runs cover 4/4 subclasses.

## 9. Statistical methods & limitations

- Primary statistic: mean over 10 S3 seeds − deterministic S2, on 2000 SHARED stratified paired test resamples; 95% percentile CI.
- ITT fallback = base rate of the reported metric (test prev for AP; target pi for prevalence-adjusted AP).
- Matched controls: same metric on sampler + all controls; CRN seed = SHA-256(dataset,setting,budget,k,m); raw draws preserved.
- Limitations: single fixed split per dataset; SIMULATED gold oracle (no real LLM labeling); Civil toxicity binarised from aggregate human scores; prevalence-adjusted AP assumes stable class-conditional score distributions; full-pool is a reference not a ceiling; matched-control mechanism is descriptive, not causal; in-process isolation is not a sandbox.

## 10. Unresolved assignment requirements

- Real LLM-teacher labeling + agreement (no budget authorised).
- FAST-LTS (the proposal's cluster-adaptive method, formerly called S4) IS implemented and evaluated (see §3b/§4b). Its oracle runs are EXPLORATORY per docs/PREREGISTRATION.md.
- Full table-level P@k/R@k table (interfaces specified).
- Written paper (STOP before paper, by instruction).
See docs/ASSIGNMENT_AUDIT.md for the full matrix.

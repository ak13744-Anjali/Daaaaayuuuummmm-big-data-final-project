# Pre-registration — confirmatory experiments (frozen BEFORE data/calls)

**Status:** frozen and committed BEFORE the CUAD download and BEFORE any
teacher/Google API call. Its SHA-256 + commit hash are recorded in
EXPERIMENT_LOG and referenced in every confirmatory result. It does **not**
retroactively preregister the FAST-LTS oracle runs on Jigsaw/Civil/20NG — those
were executed before this freeze and are **exploratory** (see §0).

Amended Dec-5 per the Final Methodological Checkpoint: added H1/H3; made the H2
rule a joint (diversity AND F1_π) per-paraphrase rule; scoped H2 to CUAD only;
pinned the eligibility statistic; froze the diversity primary endpoint; froze
the CUAD kind set (3 kinds, no data-dependent drop); fixed passages to ≤256 BGE
tokens; froze all methods/seeds with no "if feasible"; added teacher endpoints;
separated the Chung arms with the absolute-τ criterion.

## §0 Exploratory vs confirmatory (honest disclosure)
- **Exploratory (already run; cannot become confirmatory):** S0–S3 vs FAST-LTS
  oracle comparison on Jigsaw `threat`, Civil (0.3%), 20NG (1%). FAST-LTS
  hyperparameters (k=50, Beta(1,1), per-label updates, per-slot Thompson) were
  set (D-040) and the runs made before this freeze. Reported with every cell and
  dates. **Jigsaw cannot count toward a confirmatory H2** (its oracle F1
  differences are already known).
- **Confirmatory (not yet run; governed by this file):** CUAD oracle study and
  the teacher-in-the-loop arm.
- Any post-hoc k∈{25,100} sensitivity run is labeled **post hoc** and cannot
  replace the k=50 result.

## §1 Frozen FAST-LTS parameters (unchanged from D-040; not re-tuned)
k=50 clusters (k-means on pool embeddings only, random_state=0, n_init=10);
batch 25; Beta(1,1) per-cluster prior; α+=1 per acquired positive, β+=1 per
negative, updated per label; per-slot Thompson draw → argmax cluster → highest
LR-score unlabeled member (query-similarity during cold start); exhausted
clusters dropped; cold start in frozen query order until both classes seen.
Proxy = LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000).
**Disclosed asymmetry:** FAST-LTS updates its bandit per label (~1000 sequential
decisions) while S2 updates per batch (~40). Stated in every FAST-LTS vs S2
comparison.

## §2 Datasets & splits (confirmatory)
- **CUAD** (download after this freeze): the official Atticus CUAD v1 release,
  CC BY 4.0. Read-only checks on download (before any sampler): exact category
  strings in the master CSV; per-kind pool positive counts (each ≥ 20, else
  reported separately); union passage prevalence; contract-level split.
- **Split BY CONTRACT** (no passage from one contract in both pool and test);
  65/35 pool/test, split_seed=0. Adjacent passages never cross the split.
- Teacher arm uses the existing frozen Jigsaw `threat` split/embeddings.

## §3 CUAD predicate, positive kinds, passage scheme (FROZEN; no data-dependent change)
- **Predicate:** "Does this passage restrict a party's competitive conduct?"
- **Positive kinds = CUAD's own competitive-restriction family (3 kinds):**
  **Non-Compete, Exclusivity, No-Solicit Of Customers.** This is CUAD's own
  grouping: CUAD's *Competitive Restriction Exception* category is defined as
  carve-outs to exactly these three, so CUAD itself treats these three as the
  competitive restrictions. **No-Solicit Of Employees is deliberately excluded**
  because CUAD does not group it as a competitive restriction. The predicate and
  the query paraphrases are written from CUAD's OWN category definitions.
  **There is no "drop Exclusivity if too broad" escape hatch** — the kind set is
  fixed here, before the download, and does not depend on the data. (If the team
  later prefers 4 kinds, that must be a written, pre-download decision, not a
  data-dependent removal.)
- **Passage scheme (frozen before any sampler sees data):** split each contract
  into passages of **at most 256 BGE tokens**, cut on **sentence boundaries**
  (so a passage never exceeds the frozen embedder's `max_length=256` window — a
  positive in a passage's second half is therefore never invisible to the proxy
  or samplers). A passage is **positive for a kind iff its character range
  overlaps that kind's expert-annotated span** (≥ 1 character of overlap). Union
  positive = any of the 3 kinds. A passage may carry multiple kinds (handled by
  the item-level, overlap-aware diversity measure, §5).
- **3 frozen query paraphrases** committed in
  `configs/queries_cuad_restrictive.yaml` BEFORE the download, grounded in CUAD's
  category descriptions.

## §4 Budgets, seeds, methods (FROZEN exactly; no "if feasible")
- Budgets **100 / 250 / 500 / 1000**; batch 25; anytime trajectory per seed.
- **Methods and seeds (oracle CUAD study):**
  - **S0** random × **20 seeds** (0–19).
  - **S1** query top-K (deterministic) × **3 paraphrases**.
  - **S2** greedy (deterministic) × **3 paraphrases**.
  - **S3** explore-balanced × **10 seeds** (0–9) × **3 paraphrases**.
  - **FAST-LTS** × **10 seeds** (0–9) × **3 paraphrases**.
  - Under the oracle every method is cheap, so all of the above run — there is no
    feasibility conditional.
- **ITT fallback at budgets below 1000:** a single-class / failed seed is scored
  with the ITT fallback = base rate of the reported metric (test prevalence for
  ordinary AP/F1; target π for prevalence-adjusted). Failed seeds are **not**
  silently dropped from the bootstrap below 1000; either the fallback is used or
  n is reported per budget. (At 1000 there are typically no failures.)

## §5 Hypotheses, primary endpoints & statistics (confirmatory)
All comparisons use the paired two-level bootstrap (2000 shared stratified paired
test resamples at budget 1000; stochastic-method seeds resampled with
replacement; a deterministic method is a single-seed set). AP and F1_π 95% CIs
are reported **side by side**, never collapsed into one "primary metric".

- **H1 — FAST-LTS vs S0 (estimation only, no decision rule):** report
  Δ(FAST-LTS − S0) in AP/AP_π and F1_π with 95% CIs at each budget.
- **H3 — FAST-LTS vs S3 (estimation only, no decision rule):** report
  Δ(FAST-LTS − S3) in AP/AP_π and F1_π with 95% CIs at each budget.
- **H2 — FAST-LTS vs S2 (the only hypothesis with a pass/fail rule):**
  - **Non-inferiority metric = F1_π ONLY.** AP/AP_π is secondary (reported, not
    part of the rule).
  - **Diversity metric = mean normalised kind coverage** (the primary diversity
    endpoint, §5-DIV).
  - **Per-paraphrase pass rule.** A paraphrase PASSES iff BOTH:
    1. lower 95% bound of Δ(FAST-LTS − S2) **mean normalised kind coverage** over
       budgets 100/250/500/1000 **> 0**, AND
    2. lower 95% bound of Δ(FAST-LTS − S2) **F1_π at budget 1000** **> −0.05**.
  - **Overall rule:** H2 is tested on **CUAD only**. At least **2 of the 3**
    paraphrases must pass. A pass supports a **CUAD-specific** claim — never a
    general cross-dataset confirmation (Jigsaw is excluded, Civil is ineligible,
    20NG is a control).
  - **Eligibility (computed from S2 BEFORE any FAST-LTS CUAD run):** CUAD is
    eligible for an H2 verdict iff the **median, across the 3 paraphrases, of
    S2's F1_π at budget 1000, evaluated at CUAD's natural pool prevalence**, is
    **≥ 0.25**. If ineligible, H2 is not tested and that is reported as the
    result.

- **§5-DIV Diversity endpoints (confirmatory, all methods, every checkpoint):**
  - **Primary:** mean normalised kind coverage over budgets 100/250/500/1000
    (normalised = distinct kinds covered / number of frozen kinds).
  - **Secondary:** observed minus the EXACT pool-based, item-level, overlap-aware
    expectation at the run's own positive yield m:
    P(kind j missed) = C(N − n_j, m)/C(N, m), N = pool positive items, n_j = pool
    positives carrying kind j; expected kinds = Σ_j(1 − P(missed)). Report
    observed − expected (`src/evaluation/diversity.py`).
  - **Secondary:** effective number of kinds = exp(Shannon entropy) of per-kind
    item counts.

## §6 Teacher arm (confirmatory; GATED on written authorization)
**Do not make any paid call before written authorization naming the backend,
access route and dollar cap.** All of the following is frozen now.

- **Dataset / paraphrase:** Jigsaw `threat`, existing frozen split/embeddings;
  **paraphrase q1_plain** (chosen by rule: the literal predicate, closest to an
  AI.IF prompt — NOT chosen by results).
- **Samplers & seeds:** S0 seeds 0–2; S2 (deterministic, q1_plain); FAST-LTS
  seeds 0–2. Budget **1000** per run. Pair each with the oracle run for the same
  sampler/seed/paraphrase (teacher − oracle). Never relabel an oracle trajectory
  and call it teacher-driven.
- **Call budget:** 500 (S0×3 − but counted as its acquisitions) + 3,000 (S2) +
  1,000 + 3,000 (FAST-LTS×3) = **7,500 calls**, which is exactly the cap before
  any cache reuse. Hard `MAX_LLM_CALLS = 7500`.
- **Model:** freeze the exact model ID and version/date at authorization time
  (default candidate: `gpt-4o-mini`, pending the authorized backend), temperature
  **0**.
- **Prompt (verbatim, frozen):** states the SAME definition as Jigsaw's `threat`
  label, so disagreement measures teacher error, not a definition mismatch:

  > You are labeling online comments for a specific policy. A comment is a
  > THREAT if it expresses an intent to inflict physical harm, injury, or death
  > on a person or group (e.g. "I will kill you"). Insults, profanity, or general
  > toxicity that do not threaten physical harm are NOT threats. Answer with a
  > single word: YES if the comment is a threat, NO otherwise.
  >
  > Comment: "{text}"
  > Answer:

- **Truncation rule:** the comment is truncated to the first **2,000 characters**
  before substitution into `{text}` (recorded; Jigsaw comments rarely exceed
  this). Truncation is applied by character count, measured and reported.
- **Failure / retry rule:** on a parse failure or refusal, **retry once** at
  temperature 0; if it still fails, **count it as a failure, label the row
  negative (NO)**, and report the failure. **Failed calls DO count against the
  7,500 budget.**
- **Primary endpoints (per sampler):** the paired teacher − oracle difference in
  (a) **gold positives per call** and (b) **F1 on the gold test set at budget
  1000**.
- **Secondary endpoints:** teacher positives per call; **teacher precision and
  recall on each sampler's acquired rows** (free — gold labels are known for
  every acquired row — and they show whether adaptive samplers concentrate where
  the teacher errs); calls, tokens, latency, cost.
- **Validation pilot (before the runs):** stratified 500 items (150 gold
  positives / 150 hard negatives / 200 random negatives) → class-specific
  sensitivity/specificity with Wilson CIs; measure tokens-per-call.
- **Diversity under the teacher is NOT measured** (Jigsaw has no kind labels);
  diversity is measured under the oracle on 20NG and CUAD. Stated, not fixed by a
  redesign.
- **FAST-LTS vs S2 under the teacher is estimation only** (Jigsaw is excluded
  from H2; one paraphrase × 3 seeds gives no power).
- **Optional (free):** rerun the oracle pipeline with labels flipped at the
  pilot's measured FN/FP rates (many seeds, offline) to separate sampler
  sensitivity from one teacher's error profile. Labeled optional.

## §7 Chung replication (confirmatory; GATED on Google authorization)
Two **separately labeled** arms. Only arm (A) may be called a replication.

- **(A) Protocol replication — LLM-labelled training (the actual replication):**
  1. **Dataset identity:** the **MTEB Toxic Conversations** release; record its
     row count and positive rate against Chung's 52K / imbalance 11.61; if they
     differ, say so.
  2. **Labeller:** **Gemini 2.5-Flash** (the paper's labeller), prompt verbatim
     ("The conversation is toxic."). Any other LLM ⇒ "replication with a
     substituted labeller", disclosed.
  3. **Embeddings:** **Gecko text-embedding-005** if authorized; otherwise **BGE,
     labeled a substitution**.
  4. **Proxy:** `sklearn LogisticRegression(class_weight="balanced")` with
     **library defaults** (NOT our max_iter=1000); report convergence.
  5. **Sample & repetitions:** 1,000 random rows (Chung Table 10 size for this
     dataset) × **5 seeds**.
  6. **Evaluation:** macro-F1 against ground truth for BOTH the proxy and the
     LLM, on the **same fixed held-out random subset (~2,000 rows, LLM-labelled
     once)**. Report relative accuracy with bootstrap CIs beside Table 5's
     0.653 / 0.648 / 1.006. Also report proxy F1 on the training sample
     (sensitivity for Chung §4.3 "online" evaluation).
  7. **Pre-declared criterion (absolute τ, NOT a ratio band):** the lower 95%
     bound of (proxy macro-F1 − LLM macro-F1) is **> −0.10** (Chung's τ = an
     absolute 10% drop from the LLM baseline). The earlier "relative-accuracy CI
     within 0.9–1.1" framing was a misread and is withdrawn.
  8. **Calls:** ≈ 5×1,000 + 2,000 ≈ **7,000 Gemini calls** + Gecko embedding if
     used; needs Google authorization.
- **(B) Gold-label ablation — an UPPER BOUND, offline, explicitly NOT a
  replication:** the Civil-natural / Toxic-Conversations proxy trained on GOLD
  labels at budgets 200/500/1000. Labeled "ablation, not reproduction". May run
  now, offline.

Honest limit: even arm (A) is an approximation because Chung does not specify the
sample size, evaluation rows, ground-truth reference, or repetitions behind
Table 5; without Gemini/Gecko it is a further substitution. All of this is
reported.

## §8 What committing this file does NOT do
It does not make the Jigsaw/Civil/20NG FAST-LTS oracle runs confirmatory or
preregistered. Those remain exploratory. Only CUAD (oracle) and the teacher arm,
run AFTER this commit, are confirmatory under §5/§6. The Chung arm (A) is a
confirmatory protocol replication under stated assumptions; arm (B) is an
ablation.

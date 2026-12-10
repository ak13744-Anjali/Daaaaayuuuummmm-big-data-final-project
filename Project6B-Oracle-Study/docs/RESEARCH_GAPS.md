# RESEARCH GAPS

**Project:** Query-Guided Adaptive Sampling for Rare-Positive Semantic Filters
**Date:** 2026-11-28 · **Stage:** Step 1 · **Revised:** Step 1.5

This document separates **what is already established**, **what techniques
already exist**, **unsupported assumptions** (including ones in our own team
notes), **genuinely open questions**, **the experiments we propose**, and
**claims we must avoid**. Every attribution is tagged with the verification
status from `LITERATURE_MATRIX.md`.

---

## Step 1.5 revision — reframing + novelty impact of P9–P12

**Revised primary question (see `RESEARCH_QUESTION.md`):** the project is now an
**empirical study of positive discovery vs. downstream proxy quality** — does
finding *more* positives reliably yield a *better* proxy, or can
exploration-balanced sampling generalise better while finding *fewer* positives?

**Novelty impact of the four added works — our claimable contribution shrinks:**

- **PROBE (P9, Nov 2026)** already does selectivity-adaptive rare-positive
  sampling + lightweight proxy + calibrated LLM routing on positive rates down to
  ~2×10⁻⁵. ⇒ We must **not** claim adaptive rare-positive discovery as novel;
  cite PROBE as concurrent related work.
- **OASIS (P11, Nov 2026)** already couples a query-agnostic prior with
  query-adaptive sampling + early stopping + adaptive calibration. ⇒ The
  **query-guided + adaptive hybrid is not novel** as a system.
- **AutoTAR/CAL (P10, 2015)** is a 15-year-established query-seeded greedy
  relevance-feedback method. ⇒ Our baseline #3 is a **reimplementation**, not an
  idea of ours.
- **Efficient Nonmyopic Active Search (P12, ICML 2017)** gives the theory that
  greedy positive-maximisation can be suboptimal and that exploration helps —
  but it optimises *positives found*, not *proxy F1*.

**What remains genuinely ours (narrow, honest):** a controlled empirical
characterisation, with a **lightweight LR proxy** and a **shared fixed labeling
budget**, of *whether and when positive-discovery count predicts held-out proxy
quality* across prevalence levels — including the possibility (open in P12) that
**exploration-balanced** acquisition beats discovery-greedy acquisition on
downstream F1/AP even while finding fewer positives. This is a measurement
question none of P9–P12 answers directly for an LR proxy under a fair budget.

---

## A. Established findings (do not re-claim as our contribution)

1. **Embedding + logistic-regression proxies can replace per-row LLM filtering
   with ~100× cost/latency reduction at similar quality — when positives are not
   too rare.** (Chung ✅, imbalance ≤ ~12:1 in Table 3.)
2. **Random sampling is the practical default** because stratified active
   learning is enormously slower (Top-K 43,761×, AL 51,639× vs random on Toxic
   Conversations; Chung Table 10 ✅).
3. **Class weighting is a stable, cheap imbalance fix** for labels already in
   hand (Chung ✅). SMOTE/downsampling help less and cost more.
4. **When positives are extremely rare (≈1 relevant per 5K), proxy training is
   "near impossible" and the system falls back to the LLM** (Chung ✅).
5. **A cluster + Thompson-sampling bandit that prioritises predicted-positive
   rows finds rare positives far better than random/keyword sampling**, reaching
   text F1 0.816–0.872 for ~$40/task labeling (LTS ✅).
6. **Restricting candidates to nearest neighbours of labeled positives makes
   rare-concept active search both cheap and effective** (SEALS ✅: 0.31% of
   labels can match full supervision AP).
7. **Anchor-based subpools with dynamic anchors promote minority-class discovery
   and cut runtime hours→minutes** (AnchorAL ✅).
8. **Good classifier metrics ≠ trustworthy selection results; selection can be
   given statistical guarantees** (SUPG ✅ abstract).

---

## B. Existing techniques we will *reuse*, not invent

| Technique | Source | We reuse it as |
|---|---|---|
| Embedding + LR proxy, weighted training | Chung | Baseline 1 & the proxy inside every method |
| Random sampling baseline | Chung | Baseline 1 |
| k-means clustering of embeddings | LTS / TASTI | Baselines 3, 4 & ablations |
| Thompson-sampling cluster bandit | LTS | Baseline 3 & Proposed method |
| Query/prompt-embedding seeding | team notes; adjacent to SEALS/AnchorAL | Baseline 2 & Proposed method init |
| Nearest-neighbour expansion around positives | SEALS / AnchorAL | diversity/exploration component |
| Precision/recall selection guarantees | SUPG | (stretch) trust/fallback analysis |

Because B exists, **the novelty cannot be any single component.** It can only be
in (i) the *specific combination*, (ii) a *measured characterisation* of when it
helps/hurts, or (iii) the *lightweight-proxy-in-the-loop* speed/accuracy
trade-off. We commit to framing the contribution at that level.

---

## C. Unsupported assumptions (flagged — several are in our own notes)

> These appear in the team proposal / brainstorm PDFs and must be treated as
> hypotheses, not facts.

1. **"Generate embeddings for 100K rows in a few seconds."** (team proposal) —
   **Unsupported.** BGE-small on CPU/MPS is far slower than that. The Step-1
   prompt explicitly warns against this assumption. → must *measure* (Step 2).
2. **"LTS doesn't work on unbalanced datasets."** (team brainstorm) —
   **Not established.** LTS was *designed for* ~5% positives and works there. We
   have **no evidence** it fails at 0.1–1%; claiming so without an experiment
   would misrepresent the authors. → candidate experiment, not a premise.
3. **Query-guided initialization improves rare-positive discovery.** — Our core
   **hypothesis**, not a result. Query-embedding seeding can also be *biased*
   toward the obvious phrasing of the predicate and miss atypical positives.
4. **A hybrid (query + cluster-bandit) beats each part.** — Hypothesis. The
   prompt forbids assuming it; ablations must test it.
5. **LR proxy in the loop keeps LTS quality at a fraction of the cost.** —
   Hypothesis; the accuracy/sample-efficiency cost of dropping BERT is unknown.

---

## D. Genuinely open questions (candidate gaps)

For each: problem → who addresses it → what they show → their stated limits →
what's untested → how we'd test it → feasibility by Dec 9.

### G1. Does LTS-style discovery survive at 0.1–1% prevalence (vs ~5%)?
- Addressed by: LTS (✅ at ~5%); Chung (✅ shows random+LR *fails* at ≪1%).
- Shown: LTS beats random at 5%; Chung falls back below ~1%.
- Untested: LTS-style bandit at 1%, 0.5%, 0.1% with a controlled prevalence
  sweep on the *same* predicate.
- Our test: Experiment A1 prevalence sweep (Civil Comments / Jigsaw threat).
- Feasible: **Yes** (gold-label simulation, cheap).

### G2. Does query-guided initialization help beyond cluster-bandit alone?
- Addressed by: SEALS/AnchorAL (✅ neighbourhood/anchor retrieval helps). Query-
  *prompt* embedding as the seed (vs labeled positives) is less studied.
- Untested: prompt-embedding seed vs random seed vs positive-anchor seed, under
  fixed budget, with the LR proxy.
- Our test: Baseline 2 vs Baseline 3 vs Proposed; ablation "no query init."
- Feasible: **Yes.**

### G3. Does query-embedding seeding cause positive-mode collapse (bias)?
- Addressed by: implied by SEALS's "local exploration" limitation (✅), not
  measured for *prompt*-seeding specifically.
- Untested: diversity of discovered positives (distinct Jigsaw subtypes /
  positive-cluster coverage) under query-seeded vs diversified sampling.
- Our test: diversity metrics in `EXPERIMENT_DESIGN.md` §metrics.
- Feasible: **Yes** where human sub-labels exist (Jigsaw six labels).

### G4. Do sampling gains translate into held-out **F1**, or just "positives found"?
- Addressed by: LTS reports final F1 (✅); Chung warns metrics can look fine
  with few positives (✅).
- Untested on our datasets/proxy: whether more/diverse positives actually raise
  held-out F1 for an **LR** proxy, or saturate.
- Our test: report positives-found *and* held-out F1/PR-AUC jointly.
- Feasible: **Yes.**

### G5. First-query vs amortized cost — when does an expensive sampler pay off?
- Addressed by: Chung quantifies sampling overhead (✅ Table 10); LTS notes
  one-time sampling cost amortized over many inferences (✅).
- Untested: break-even analysis for *our* adaptive sampler with cached
  embeddings/clusters, as a function of table size and prevalence.
- Our test: efficiency decomposition + amortization analysis.
- Feasible: **Yes** (measured wall-clock, no paid calls needed).

### G6. Impact of noisy teacher labels on the LR proxy.
- Addressed by: Gilardi (⚪), LTS Table 6 (label quality depends on LLM, ⚪).
- Untested with our setup.
- Our test: gold-label simulation with injected label noise; (optional) real-LLM
  agreement vs gold.
- Feasible: **Partly** — noise-injection yes; real-LLM agreement needs budget.

### G8. Does finding *more* positives reliably give a *better* proxy? (NEW — now primary)
- Addressed by: LTS/PROBE assume discovery→quality (✅ they report final F1);
  Jiang et al. (P12 🟡) optimise discovery alone; none isolate the
  discovery-count → held-out-proxy-F1 relationship under a **fixed shared
  budget** for an **LR** proxy.
- Untested: whether exploration-balanced acquisition (fewer positives, broader
  negatives) yields equal/better held-out F1/AP than discovery-greedy.
- Our test: correlate acquired-positive-count with held-out F1/AP across methods,
  budgets, prevalence, seeds (E-A1, E-J1).
- Feasible: **Yes** (gold-sim). This is the study's centre of gravity.

### G7. Failure mode when **zero** positives are acquired.
- Addressed by: Chung (training "near impossible", ✅) describes it; nobody
  characterises frequency vs budget/prevalence systematically for these samplers.
- Our test: measure P(zero positives) across methods, budgets, seeds (we can
  also compute it analytically for random — see DATASET_AUDIT).
- Feasible: **Yes.**

---

## E. Experiments we propose (summary; full design in EXPERIMENT_DESIGN.md)

1. Prevalence sweep (A1) across methods, budgets, 20 seeds — targets G1, G4, G7.
2. Query-init ablations — targets G2, G3.
3. Diversity measurement on **20 Newsgroups** distinct subclasses — targets G3.
   (CORRECTION, Step 2: Jigsaw's overlapping labels are NOT distinct positive
   subtypes of a single target, so diversity is measured on 20NG, not Jigsaw.)
4. Efficiency decomposition + amortization — targets G5.
5. Label-noise sensitivity (simulation) — targets G6.
6. (Stretch) real-LLM slice on a small subset — targets G6 real.

---

## F. Claims we must NOT make

- ❌ "LTS fails on imbalanced data." (No evidence; contradicts its design regime.)
- ❌ "Our hybrid is state-of-the-art / novel." (Components all exist; novelty is
  narrow and must be stated as such.)
- ❌ "We reproduce Chung et al." unless embeddings, teacher, prompts, splits, and
  budgets match — they will **not** (we use BGE-small + gold/different teacher).
  We will say "Chung-*style* baseline," not "reproduction."
- ❌ "Embedding 100K rows takes seconds." (Must be measured.)
- ❌ Any speedup claim based only on LR training time (must include sampling +
  embedding + clustering overhead).
- ❌ Statistical significance from a stated test alone; five seeds are not
  sufficient — use 20 seeds for stochastic methods (PROTOCOL §6).
- ❌ Treating unjudged BEIR documents as confirmed negatives (see DATASET_AUDIT).
- ❌ Reporting simulated gold-oracle numbers as real-LLM results.
- ❌ (Step 1.5) Claiming adaptive rare-positive discovery, query-guided
  initialization, the query+adaptive hybrid, or greedy relevance feedback as
  **novel** — PROBE, OASIS, AutoTAR/CAL, and nonmyopic active search predate or
  concur with us. Cite them.
- ❌ Assuming "more positives ⇒ better proxy" — that is the hypothesis under test
  (G8), not a premise.
- ❌ Calling methods "equally label-efficient" when they consume different total
  supervision (init + calibration + validation all count; see EXPERIMENT_DESIGN).
- ❌ Treating overlapping Jigsaw labels as distinct semantic subtypes of the
  target (diversity must come from a dataset with explicit subclasses, e.g. 20NG).

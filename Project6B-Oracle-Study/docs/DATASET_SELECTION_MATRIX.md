# DATASET SELECTION MATRIX

**Project:** Query-Guided Adaptive Sampling for Rare-Positive Semantic Filters
**Date:** 2026-11-28 · **Stage:** Step 1

Scores are a planning judgement (1 = poor, 5 = excellent) from the Step-1
metadata review, **not** measurements. They guide selection; they are not results.

| Criterion | Civil Comments | Jigsaw | BEIR | MTEB (Toxic Conv.) |
|---|---|---|---|---|
| Natural rarity (needle regime) | 5 (tunable to 0.1%) | 5 (threat 0.30%) | 5 (SciFact ~1 rel/5K) | 2 (~8% minority) |
| Predicate complexity / nuance | 3 (toxicity threshold) | 4 (threat vs insult subtlety) | 5 (per-query relevance) | 2 (broad toxicity) |
| Label completeness | 4 (scores for all) | 4 (full train; `-1` test rows) | **2 (qrels incomplete)** | 4 |
| Annotation quality | 3 (aggregate fractions) | 3 (multi-annotator, noisy) | 4 (expert pooled) | 3 (crowd) |
| Dataset size | 2 (~2M; heavy) | 4 (160K; manageable) | 4 (3.6K–171K) | 4 (52K) |
| Ease of access | 5 (HF, CC0) | 4 (Kaggle login) | 3 (per-set download) | 5 (HF/MTEB) |
| Compute cost (embed) | 2 (2M rows is large) | 4 | 4 | 4 |
| Expected positive counts under budget | 5 (controllable) | 4 | 2 (very few) | 5 |
| Controlled-experiment fit (prevalence sweep) | **5** | 4 | 2 | 3 |
| Independent evaluation (clean held-out F1) | 4 | 4 | **2 (unjudged≠neg)** | 4 |
| Relevance to prior papers | 4 (CC used widely) | 5 (classic rare labels) | 5 (Chung fall-back regime) | **5 (in Chung Table 3)** |
| Research contribution potential | 4 | 5 | 4 (but risky) | 3 (baseline anchor) |
| Risk / limitation | size + threshold noise | label overlap, noise | **incomplete labels, 12-day risk** | mild imbalance only |

---

## Recommended three-dataset combination

The assignment asks for ≥3 datasets covering (1) a lightweight-proxy benchmark,
(2) a naturally rare-positive task, (3) a nuanced predicate.

1. **MTEB — Toxic Conversations** → the **Chung-style proxy benchmark**. It is in
   Chung's Table 3 and is the dataset behind the verified Table-10 overhead
   numbers. Anchors our baselines to prior work.
2. **Jigsaw Toxic Comments** (`threat` 0.30%, `identity_hate` 0.88%,
   `severe_toxic` 1.00%) → the **naturally rare-positive task** with human
   **sub-labels** that enable the diversity metric (distinct positive subtypes).
3. **Civil Comments** → the **controlled fixed-predicate prevalence sweep (A1)**
   plus the separate threshold/difficulty sweep (A2). Continuous scores make it
   the cleanest instrument for "where does the proxy break?"

This set is deliberately **not** the team proposal's original pair (Civil
Comments + BEIR). Rationale:
- It adds a direct tie to Chung (MTEB/Toxic Conversations) that the original pair
  lacked.
- It adds **natural** rarity with usable sub-labels (Jigsaw) rather than relying
  only on *artificially* thinned Civil Comments.
- It keeps the strongest controlled instrument (Civil Comments) while **demoting
  BEIR to optional**, because BEIR's incomplete judgments make clean binary-F1
  claims risky inside a 12-day window.

## Optional / stretch

- **BEIR SciFact or FiQA** as a 4th dataset *if* time allows, reported with the
  judged-vs-unjudged caveat and evaluation restricted to the judged pool. High
  scientific value (Chung's exact fall-back regime), high schedule risk.

## Decisions requiring team review

- Confirm demoting BEIR from "benchmark-and-prove" (team proposal) to optional.
- Confirm adding MTEB/Toxic Conversations as the Chung anchor.
- Confirm the primary rare target for the headline experiment: `threat` (sharpest
  needle) vs `identity_hate`/`severe_toxic` (slightly more positives, more stable).


---

## Step 2 update (see PROTOCOL §3)

Final dataset set frozen in PROTOCOL:
1. **Jigsaw** (`threat`, `identity_hate`) — naturally rare positives. **Loaded &
   run (threat) in Step 2** via the verified public HF mirror (159,571 rows).
2. **Civil Comments** — controlled fixed-predicate prevalence sweep (loader stub).
3. **20 Newsgroups** (headers/footers/quotes removed) — the **positive-subtype
   diversity** dataset (replaces the earlier mistaken plan to treat Jigsaw's
   overlapping labels as subtypes).
4. **Toxic Conversations** — Chung-style anchor; **source overlaps Civil
   Comments**, so results on both are NOT independent cross-dataset
   generalization.

**BEIR: deferred** (incomplete qrels; unjudged ≠ negative). May return as an
optional supplement with judged-pool-only evaluation.

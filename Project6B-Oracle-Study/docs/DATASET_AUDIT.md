# DATASET AUDIT

**Project:** Query-Guided Adaptive Sampling for Rare-Positive Semantic Filters
**Date:** 2026-11-28 · **Stage:** Step 1 (metadata only — no large downloads)

**Verification legend:** ✅ verified this session · 🟡 metadata/snippet · ⚪ prior
knowledge, to confirm on download. Prevalences marked 🟡/⚪ **must be re-measured
from the downloaded data** before any claim.

---

## Dataset A — Civil Comments (`google/civil_comments`)

| Field | Value | Status |
|---|---|---|
| Size | ~1.8–2M comments | ⚪ |
| Fields | `text`, continuous `toxicity` + sub-scores (`severe_toxicity`, `obscene`, `threat`, `insult`, `identity_attack`, `sexual_explicit`), each in [0,1] | ⚪ |
| Labels | **Continuous human-annotator fractions**, not binary | ⚪ |
| Splits | train / validation / test provided on HF | ⚪ |
| Licence | **CC0** (public domain) | 🟡 |
| Access | HuggingFace `datasets` | ✅ page reachable |

**Why it's valuable:** continuous toxicity ⇒ choosing a cutoff sets the positive
share anywhere from common to extremely rare — ideal for a **controlled
prevalence sweep** on a *fixed* predicate.

**Required methodological split (per prompt):**
- **A1 — fixed-predicate prevalence sweep.** Fix "positive = toxicity ≥ θ" for a
  single θ; vary prevalence *only* by controlled subsampling of the acquisition
  pool to 5% / 1% / 0.5% / 0.1%. Hold out a fixed, untouched evaluation set at
  the natural prevalence. P(≥1 positive) under random sampling (computed ✅):

  | prevalence | b=100 | b=250 | b=500 | b=1000 |
  |---|---|---|---|---|
  | 5.0% | 0.994 | ~1.000 | ~1.000 | ~1.000 |
  | 1.0% | 0.634 | 0.919 | 0.993 | ~1.000 |
  | 0.5% | 0.394 | 0.714 | 0.918 | 0.993 |
  | 0.1% | 0.095 | 0.221 | 0.394 | 0.632 |

- **A2 — toxicity-threshold sweep.** Change θ itself (e.g. 0.5 vs 0.8). This
  changes the **target concept / predicate difficulty**, so it is reported as a
  **separate experiment**, not conflated with A1.

**Label-quality limitation:** `toxicity` is an **aggregate of multiple human
annotators** (a fraction who found it toxic), not a single gold binary. Binarising
by a threshold discards disagreement and makes near-threshold items noisy gold.
Must be disclosed in the paper; consider reporting results at ≥2 thresholds.

**Duplicates:** near-duplicate comments are plausible in a 2M-row scrape; de-dup
check required before sweeps (hash + embedding-NN). Not yet done.

---

## Dataset B — Jigsaw Toxic Comment Classification Challenge (Kaggle)

| Field | Value | Status |
|---|---|---|
| Train size | **159,571** rows | ✅ (multiple sources) |
| Test size | **153,164** rows | ✅ |
| Columns | `id`, `comment_text`, 6 binary labels | ✅ |
| Labels | `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate` (**non-exclusive, overlapping**) | ✅ |
| Test labels | released, but with **`-1` = excluded from scoring** (must be filtered) | ✅ |
| Source | Wikipedia talk-page comments | ✅ |
| Licence | CC0 for annotations (Kaggle terms apply) | ⚪ confirm |

**Measured prevalences (cross-confirmed ✅; re-measure on download):**

| label | prevalence | train count (≈) |
|---|---|---|
| toxic | 9.58% | 15,294 |
| obscene | 5.29% | 8,449 |
| insult | 4.94% | 7,877 |
| severe_toxic | **1.00%** | 1,595 |
| identity_hate | **0.88%** | 1,405 |
| threat | **0.30%** | 478 |
| any toxic subtype | ~10.2% | 16,225 |

**Random-sampling positive-discovery analysis (computed ✅, hypergeometric,
N=159,571):**

| label | budget | E[positives] | P(0 positives) |
|---|---|---|---|
| threat (0.30%) | 100 | 0.30 | **0.741** |
| threat | 250 | 0.75 | 0.472 |
| threat | 500 | 1.50 | 0.223 |
| threat | 1000 | 3.00 | 0.049 |
| identity_hate (0.88%) | 100 | 0.88 | 0.413 |
| identity_hate | 500 | 4.40 | 0.012 |
| severe_toxic (1.00%) | 100 | 1.00 | 0.366 |
| severe_toxic | 500 | 5.00 | 0.007 |
| obscene (5.29%) | 100 | 5.29 | 0.004 |

**Interpretation:** `threat` is the sharpest needle — a 100-label random budget
finds **nothing 74% of the time**, and 1000 labels yield only ~3 positives on
average (too few to train a stable LR proxy). This is exactly the regime where a
better sampler could matter, and the variance across seeds will be large ⇒ **≥5
seeds mandatory**.

**Three independent rare predicates:** `threat`, `identity_hate`, `severe_toxic`
can each be a binary filter. Because labels **overlap**, we must **not** use any
other label to guide acquisition for a given target unless we define that as a
separate, documented experiment (prompt requirement).

**Note:** comments are untrusted user text. This matters only for an LLM labeler, which this study does not use.

---

## Dataset C — BEIR (SciFact, FiQA, SCIDOCS, NFCorpus, TREC-COVID)

| Dataset | Corpus | Queries | Rel docs/query | Status |
|---|---|---|---|---|
| SciFact | **5,183** | 1,109 claims (300 test) | **1.1** | ✅ (corpus size), Chung Table ✅ |
| FiQA-2018 | ~57K | 648 | **2.6** | ✅ Chung Table |
| SCIDOCS | ~25K | 1,000 | **4.9** | ✅ Chung Table |
| NFCorpus | ~3.6K | ~323 | high (many judged) | ⚪ |
| TREC-COVID | ~171K | 50 | **493.5** | ✅ Chung Table |

Format: `corpus` / `queries` / `qrels` (relevance judgments). Licences vary per
dataset; mostly research-use, must check each. 🟡

**Critical evaluation issue (per prompt):** BEIR qrels are **incomplete** — most
corpus documents are **unjudged**, not confirmed negatives (standard TREC pooling
limitation). Therefore:
- Treat a document as negative only if it is **judged non-relevant**; an
  **unjudged** document is *unknown*, not negative.
- Ordinary binary precision/recall/F1 over "judged-relevant vs everything else"
  is **not fully valid** and must be reported with that caveat, or restricted to
  the judged pool.
- qrels must be **firewalled from acquisition**: the sampler may never read
  relevance labels; they are evaluation-only.

**Suitability:** query relevance *can* be posed as a nuanced per-query semantic
predicate ("is this document relevant to Q?"), and SciFact/FiQA/SCIDOCS sit
exactly in Chung's fall-back regime — scientifically the most interesting, but
the incomplete-label problem makes clean F1 claims hard within 12 days. ⇒ keep as
**optional stretch**, not a primary dataset.

---

## Dataset D — MTEB classification benchmarks

Candidates and their relevance to a **Chung-style baseline** (Chung used several
of these exact sets):

| Set | In Chung Table 3? | Imbalance ratio (Chung ✅) | Binary predicate | Note |
|---|---|---|---|---|
| **Toxic Conversations** | **Yes** | **11.61** (52K rows) | "the conversation is toxic" | Best anchor to Chung; also the set behind the Table-10 overhead numbers |
| Tweet Sentiment | Yes | 2.21 (31K) | positive sentiment? | balanced-ish |
| Emotion | Yes | 9.37 (16K, 6-class) | e.g. "emotion is fear?" | one-vs-rest rare class |
| Banking77 | Yes | 3.03 (13K, 77-class) | multi-class (direction D) | not binary-native |
| Amazon Polarity | ⚪ | balanced | positive review? | easy control |

**Recommendation for D:** use **Toxic Conversations** as the Chung-style anchor —
it is in Chung's benchmark *and* is the dataset whose sampling-overhead numbers
we verified (Table 10), giving a clean tie-in. Human-label provenance is
crowd/platform annotation (⚪ confirm on download).

**Reproduction caveat:** even using the same set, we will **not** match Chung's
embeddings (BGE-small vs Gecko), teacher (gold/other vs gemini-2.5), prompts,
splits, or budgets ⇒ we call it a **Chung-*style* baseline**, never a
reproduction.

---

## Cross-dataset label-quality concerns (open)

- Civil Comments: aggregate human scores → threshold noise near the cutoff.
- Jigsaw: human multi-label; known annotation noise/ambiguity; `-1` test rows.
- BEIR: incomplete judgments (unjudged ≠ negative).
- MTEB/Toxic Conversations: crowd labels, provenance to confirm.

None of these is disqualifying; all must be **disclosed** and handled as in
`EXPERIMENT_DESIGN.md`.

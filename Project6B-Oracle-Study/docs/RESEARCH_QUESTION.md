# RESEARCH QUESTION

**Project:** Query-Guided Adaptive Sampling for Rare-Positive Semantic Filters
**Track:** B — Finding Positives Cheaply · **Date:** 2026-11-28 · **Stage:** Step 1
**Status:** provisional (to be finalized after team review)

---

## Primary research question (FROZEN in Step 2 — see PROTOCOL.md)

> **At fixed small labeling budgets under extreme class imbalance, does finding
> more positive examples improve the downstream semantic-filter proxy, or does
> the *selection* of which examples are labeled matter independently?**

The matched-composition control (PROTOCOL §7) is the instrument that separates
"composition" (how many positives/negatives) from "selection" (which specific
examples). Phrasing aligned with PROTOCOL; the Step-1.5 wording below is kept
for history.

The project is now primarily an **empirical investigation of positive discovery
versus downstream proxy quality**. The team's query-guided adaptive cluster
sampler remains one of the planned experimental comparisons; it is **not**
assumed to be novel or the winning method.

> **Previous (Step 1) framing**, retained for history (see DECISION_LOG D-009):
> "does query-guided + adaptive cluster exploration discover more/diverse rare
> positives than random and improve the LR proxy without excessive overhead?"
> That framing assumed discovery→quality; the revised framing makes that link
> the object of study rather than a premise.

## Secondary questions

- Does query-guided sampling outperform random acquisition?
- Does acquiring more positives improve held-out F1 and average precision?
- Do biased acquisition strategies produce unreliable proxy-quality estimates?
- How does the discovery–quality relationship change with prevalence?
- What is the total computational cost of more sophisticated sampling?

## Planned baseline comparisons (core)

1. Uniform random sampling. **(implemented in Step 1.5)**
2. Query-similarity top-K sampling. *(planned)*
3. Greedy relevance-feedback sampling with a lightweight proxy (≈ AutoTAR/CAL,
   Cormack & Grossman 2015). *(planned)*
4. Greedy relevance feedback with reserved random exploration. *(planned)*
5. Query-guided cluster-adaptive hybrid sampling. *(planned)*

A SEALS-style or LTS-inspired comparator may be added later if feasible. Only
**random sampling** is implemented in Step 1.5.

## Scope boundaries (what we are NOT claiming)

- Not a reproduction of Chung et al. (different embeddings/teacher/splits).
- Not a claim that the hybrid is novel in its parts or state-of-the-art.
- Not a claim that LTS fails under imbalance.
- Primary comparisons use a **gold-label simulation oracle** for reproducibility;
  real-LLM labeling is a clearly separated, budgeted, optional slice.

## Framing for the paper (per prompt §9)

Positioned as an empirical characterisation: *where the random+LR proxy breaks,
and whether a query-guided adaptive sampler with a lightweight proxy closes the
gap at query-engine speed* — the space between Chung (fast proxy, mild
imbalance) and LTS (rare positives, slow offline retraining).

## Datasets (see DATASET_SELECTION_MATRIX.md)

Recommended three-dataset set:
1. **An MTEB/Chung-style set (Toxic Conversations)** — Chung-style baseline anchor.
2. **Jigsaw Toxic Comments (`threat`, `identity_hate`, `severe_toxic`)** —
   naturally rare positives with human sub-labels for diversity.
3. **Civil Comments** — continuous toxicity → controlled fixed-predicate
   prevalence sweep (A1) and a separate threshold/difficulty sweep (A2).

BEIR is kept as an optional stretch benchmark with a judged-vs-unjudged caveat.

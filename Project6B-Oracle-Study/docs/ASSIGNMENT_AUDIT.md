# Assignment completeness checklist — Project 6, Track B

Snapshot dated 2026-11-30; test counts and open items have since changed (see the README). Against the handout (Track B: *Finding Positives Cheaply*) and
the course requirements. Status: FULL = fully satisfied · PARTIAL · MISSING ·
OPT = optional.

## Core requirements

| Requirement | Status | Evidence / notes |
|---|---|---|
| Sharp hypothesis / research question | ✅ | `docs/RESEARCH_QUESTION.md`, PROTOCOL: discovery vs. downstream proxy quality; S3-vs-S2 primary. |
| Read the two core papers (Chung, LTS) | ✅ | `docs/LITERATURE_MATRIX.md` (verified from PDFs). |
| ≥3 datasets incl. (1) proxy-paper benchmark, (2) naturally rare positives, (3) nuanced predicate | ✅ | Jigsaw `threat` (rare), Civil Comments (tunable rarity / nuanced toxicity), 20 Newsgroups (topic). Toxic Conversations noted as source-overlapping Civil. |
| Sampler that finds positives cheaply under a budget | ✅ | S1 (query top-K), S2 (greedy relevance feedback ≈ AutoTAR/CAL), S3 (exploration-balanced). |
| Lightweight proxy (LR) | ✅ | `LogisticRegression(class_weight=balanced,C=1,max_iter=1000)` on BGE-small embeddings. |
| Positives found per LLM call / discovery efficiency | ✅ | reported per budget (S2 ~210 vs S0 ~3 on Jigsaw). |
| Final held-out quality on gold labels | ✅ | AP primary; prevalence-adjusted AP for thinned; macro-F1 secondary (anchor). |
| Honest evaluation incl. failures | ✅ | single-class failure status, failure rates + Wilson CIs, ITT with correct fallback. |
| Reproducibility (code + scripts + figures) | ✅ | pinned data/model revisions, split + config + protocol hashes, seeds, make-figures-from-saved-results scripts. |
| Written argument / paper | PARTIAL (pending) | STOP before paper (by instruction); results package ready. |
| Connection to Chung et al. | FULL | Chung-STYLE natural-prevalence anchor (macro-F1 + AP), explicitly NOT a reproduction; differences enumerated. |

## Gold labels vs LLM labeling — EXPLICIT

| Item | Status | Notes |
|---|---|---|
| Human gold labels for evaluation | ✅ | Jigsaw/Civil/20NG all have human labels (Civil = aggregate human toxicity binarised). |
| Acquisition oracle = SIMULATED gold-label lookup | ✅ | Every result tagged "SIMULATED GOLD-LABEL ACQUISITION — NOT LLM LABELING". |
| Actual LLM teacher labeling | ❌ (not done) | No paid LLM calls were authorised; we do NOT represent gold lookups as LLM calls. |
| LLM-label-noise demonstration | ○ optional | Not required by Track B's minimum; a minimal noise-injection demo is scoped below but NOT blocking. |

The handout treats the LLM teacher as the real-world labeler but explicitly
allows gold-label simulation for reproducible algorithmic comparison; it requires
human gold labels for evaluation (satisfied). We have NOT made real LLM calls and
never present gold lookups as LLM output.

## Fully satisfied
Hypothesis; two core papers; ≥3 datasets with the three required flavors;
cheap-positive samplers; LR proxy; discovery efficiency; held-out AP/F1;
failure accounting; reproducibility; Chung-style anchor; matched-composition
decomposition; near-duplicate + subtype diagnostics.

## Partial
- Paper: deliberately deferred (stop-before-paper); a consolidated results
  package exists (`docs/RESULTS_PACKAGE.md`).
- Table-level retrieval (P@k/R@k with acquired positives counted): interfaces
  specified; pos/neg-fixed decomposition done; full P@k table not yet produced.

## Missing / not done (by design or authorization)
- Real LLM-teacher labeling + agreement study (no budget authorised).
- S4 cluster-adaptive hybrid (team's original proposal) — deferred; rationale in
  PROTOCOL; preserved for future work.
- Wildlife/LTS dataset (access/compute); CUAD/arXiv/Amazon (optional in handout).

## Optional (handout-listed, not required)
Reuters/20NG control (20NG done); MTEB reproduction (anchor instead); multimodal;
semantic joins; cost-model break-even (partially via embedding/runtime costs).

## Recommendation on an LLM-label-noise demonstration
Not required for Track B's minimum and should NOT block the numerical
corrections. If resources/authorization permit later: a *simulated* label-noise
study (flip a fraction of acquired gold labels at rates 0/5/10/20%, retrain the
proxy, measure AP degradation) is cheap, needs no API, and directly addresses
the "noisy teacher" question (gap G6). This is the recommended minimal
demonstration; a real-LLM slice would need explicit budget approval.

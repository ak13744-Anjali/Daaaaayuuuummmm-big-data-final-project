# SPECIAL CASES & FAILURE CONDITIONS

**Project:** Query-Guided Adaptive Sampling for Rare-Positive Semantic Filters
**Date:** 2026-11-28 · **Stage:** Step 1 (handling designed, not yet implemented)

**Governing rule:** never substitute fabricated labels, predictions, or metrics
to hide a failure. A failed run is a **recorded research outcome**.

| # | Case | Planned handling |
|---|---|---|
| 1 | Zero positives in labeled sample | Proxy **cannot train**; record `status=NO_POSITIVES`, emit no metrics for that run, count it toward "failure frequency vs budget/prevalence" (this is itself a result). |
| 2 | Zero negatives in labeled sample | Same: record `NO_NEGATIVES`, skip training, log. |
| 3 | Very small positive count (1–4) | Train with `class_weight="balanced"`; flag `LOW_POSITIVES`; widen CIs; do **not** oversample unless declared as an ablation. |
| 4 | Empty cluster | Skip in bandit; its Beta posterior stays at prior; never divide by zero. |
| 5 | Cluster with no acquired labels | Bandit treats as unexplored (prior mean); eligible under the exploration quota. |
| 6 | Repeated sample selection | Maintain an acquired-id set; never re-select or double-charge the budget. |
| 7 | Duplicate records | De-dup (hash + embedding-NN) before splitting; assert no duplicate across splits (leakage test). |
| 8 | Invalid LLM output | Validate vs schema; log row id + raw output; retry ≤ cap; if still invalid mark `INVALID` (never coerce to a class). |
| 9 | Teacher ≠ gold | Record disagreement rate; report as teacher-label noise; keep gold as evaluation truth. |
| 10 | Classifier convergence failure | Catch sklearn `ConvergenceWarning`/errors; raise max_iter once; if still failing record `TRAIN_FAIL` with the exception. |
| 11 | Extremely imbalanced validation set | Prefer PR-AUC/average precision; report support counts; flag if positives < 5. |
| 12 | Missing human labels | Exclude unlabeled rows from evaluation; for BEIR treat **unjudged as unknown, not negative**. |
| 13 | Unavailable dataset | Fail fast with a clear message + source URL; record the blocker in the experiment log; do not fabricate data. |
| 14 | Missing API credentials | Real-LLM mode refuses to run and says so; gold-simulation mode is unaffected. |
| 15 | CPU-only execution | Supported: BGE-small on CPU/MPS, batched; cache embeddings; expect minutes-to-hours for large corpora (to be measured, not assumed). |
| 16 | Partial experiment failure | Per-cell runs are independent + checkpointed; one failed cell is logged and skipped, others proceed. |
| 17 | Interrupted / crashed experiment | Resume from cached embeddings/clusters/labels/predictions keyed by run config; never silently restart from scratch with new randomness. |

---

## Step 2 updates (implemented + measured)

- **#1 zero positives / #2 zero negatives:** implemented in
  `LogisticRegressionProxy.fit` → raises `SingleClassError`; runner records
  `status="single_class_failure"`, `test_metrics=null` (no fabrication). Now
  **observed on real data**: Jigsaw `threat` random baseline at B=100 failed
  (0 positives) in **80% of 20 seeds** — reported as a failure rate, not hidden.
- **Failure reporting (C3):** aggregation reports (1) failure rate, (2)
  conditional AP among successes, (3) ITT AP with a stated random-ranking
  fallback (theoretical E[AP] ≈ test prevalence, kept out of raw metric fields).
- **#6 repeated selection / #7 duplicates:** context caches acquired ids (no
  double-charge); conflicting-label duplicates resolved before split (D-014).
- **#13 unavailable dataset / #14 missing credentials:** Jigsaw loader offers a
  verified public HF mirror OR a clear local-CSV blocker; no auto-download of
  gated data, no credential bypass. Real-LLM mode off by default.
- **Oracle isolation:** samplers cannot read unacquired labels (A1 refactor +
  behavioral tests), so "accidental test/label access" is now tripwired.

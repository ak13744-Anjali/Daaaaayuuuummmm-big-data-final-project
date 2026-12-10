# DECISION LOG

Methodological decisions. Each: date · decision · alternatives · evidence ·
rationale · limitations · status (provisional/finalized).

---

### D-001 · 2026-11-28 · Proxy model = embedding + logistic regression
- **Decision:** lightweight proxy is `LogisticRegression(class_weight="balanced")`
  over precomputed text embeddings.
- **Alternatives:** BERT fine-tuning (LTS), small MLP, SVM.
- **Evidence:** Chung ✅ uses embedding+LR as the proxy; LTS ✅ identifies BERT
  retraining as the per-round bottleneck.
- **Rationale:** matches Chung; makes per-round retraining ~milliseconds, which is
  the "query-engine speed" angle of our question.
- **Limitations:** LR may underperform BERT on hard predicates; part of the
  trade-off we measure, not assume.
- **Status:** finalized (revisit only if LR is clearly inadequate).

### D-002 · 2026-11-28 · Embedding model = BGE-small-en-v1.5 (primary)
- **Alternatives:** Gecko/text-embedding-005 (Chung, not freely available),
  OpenAI text-embedding-3-small (paid), larger BGE/e5.
- **Evidence:** prompt suggests BGE-small; runs on CPU/MPS; 384-dim is cheap.
- **Rationale:** free, local, reproducible, laptop-feasible.
- **Limitations:** differs from Chung's Gecko ⇒ not a reproduction.
- **Status:** provisional (may add a second model as a robustness check).

### D-003 · 2026-11-28 · Primary oracle = gold-label simulation; real-LLM optional
- **Alternatives:** real LLM for all experiments.
- **Evidence:** Step-1 constraints forbid paid calls; gold labels exist for the
  chosen datasets.
- **Rationale:** reproducible, free, fast algorithmic comparison; real-LLM slice
  added later for a labeled, budgeted agreement study.
- **Limitations:** gold simulation ignores real labeler noise (studied separately
  via noise injection, E-NOISE).
- **Status:** finalized for Step-1 scope.

### D-004 · 2026-11-28 · Dataset set = Toxic Conversations + Jigsaw + Civil Comments
- **Alternatives:** team proposal (Civil Comments + BEIR); adding MTEB sets.
- **Evidence:** DATASET_SELECTION_MATRIX; Toxic Conversations is in Chung Table 3
  ✅; Jigsaw rare-label prevalences verified ✅; Civil Comments best for a
  controlled prevalence sweep.
- **Rationale:** covers Chung-anchor + natural rarity + controlled sweep; BEIR's
  incomplete labels make clean F1 risky in 12 days.
- **Limitations:** drops BEIR from primary (kept optional).
- **Status:** provisional — **needs team review**.

### D-005 · 2026-11-28 · Separate prevalence sweep (A1) from threshold sweep (A2)
- **Evidence/rationale:** prompt requirement — changing prevalence ≠ changing
  predicate difficulty; conflating them confounds results.
- **Status:** finalized.

### D-006 · 2026-11-28 · Clustering (k-means) fit on acquisition pool, cached, predicate-independent
- **Alternatives:** transductive clustering over train+test.
- **Evidence:** leakage rules (EXPERIMENT_DESIGN §7); team caching note.
- **Rationale:** avoids test leakage; reused across prevalence/method/seed.
- **Limitations:** k is a hyperparameter (ablated: 25/50/100).
- **Status:** finalized (default); transductive only if disclosed.

### D-007 · 2026-11-28 · Report PR-AUC/average precision alongside F1
- **Evidence:** extreme imbalance makes F1-at-a-threshold fragile; Chung ✅ warns
  metrics can look fine with few positives.
- **Status:** finalized.

### D-008 · 2026-11-28 · ≥5 seeds; no significance claim without a stated test
- **Evidence:** high seed-variance predicted by random-sampling analysis.
- **Status:** finalized.

---

### D-009 · 2026-11-28 (Step 1.5) · Reframe to "positive discovery vs. downstream proxy quality"
- **Decision:** primary question becomes whether finding more positives reliably
  yields a better LR proxy, or whether exploration-balanced sampling generalises
  better with fewer positives. The query-guided adaptive hybrid stays as **one
  planned comparison**, not an assumed-novel winning method.
- **Previous framing:** "does query-guided + adaptive cluster exploration find
  more/diverse rare positives and improve the proxy?" (assumed discovery→quality).
- **Alternatives:** keep the Step-1 framing; pursue a trust/fallback (direction C)
  focus instead.
- **Evidence:** PROBE (arXiv:2611.01454 ✅ abstract), OASIS (2611.24518 ✅),
  AutoTAR/CAL (1504.06868 ✅), Jiang et al. ICML 2017 (✅ abstract) — adaptive
  rare-positive sampling and query+adaptive hybrids already exist; the
  discovery→quality link is assumed, not isolated, by prior work.
- **Rationale:** preserves an honest, feasible contribution after concurrent work
  shrank the novelty of the hybrid; the discovery-vs-quality measurement remains
  open for an LR proxy under a fair budget (gap G8).
- **Limitations:** narrower "systems novelty"; contribution is empirical.
- **Status:** finalized for Step 1.5.

### D-010 · 2026-11-28 (Step 1.5) · Fixed 0.5 threshold + report AP/PR-AUC (revises D-007/§5)
- **Decision:** primary operating point = fixed **0.5** threshold (labeled as
  such); headline metric = threshold-independent **average precision / PR-AUC**.
  Validation-F1-argmax thresholding is **dropped** from the primary study.
- **Alternatives:** argmax-F1 on validation (Step-1 default).
- **Evidence:** under extreme rarity, validation positives are too few for a
  stable F1 argmax (random-sampling analysis, DATASET_AUDIT).
- **Rationale:** avoids overfitting thresholds to tiny-positive validation sets;
  AP is imbalance-robust and threshold-free.
- **Limitations:** 0.5 is arbitrary for a probability-calibrated rare classifier;
  that is why AP is the headline. A separate budgeted threshold experiment is
  planned.
- **Status:** finalized for the primary study.

### D-011 · 2026-11-28 (Step 1.5) · Baseline #3 ≈ AutoTAR/CAL (reimplementation, not novel)
- **Decision:** the planned greedy relevance-feedback baseline is a
  reimplementation of Continuous Active Learning (Cormack & Grossman 2015),
  cited as such.
- **Status:** finalized (not implemented yet; Step 2+).

### D-012 · 2026-11-28 (Step 1.5) · Fair-budget accounting + single_class_failure status
- **Decision:** all training labels (init/pilot/seed/exploration/adaptive) count
  toward one budget B; validation/calibration supervision disclosed separately;
  one-class acquisitions recorded as `single_class_failure` with no fabrication.
- **Status:** finalized.

### D-013 · 2026-11-28 (Step 1.5) · Python 3.13 kept; sentence-transformers optional, direct-transformers embedding fallback
- **Decision:** stay on the system Python 3.13.7 for sklearn/pandas/torch work;
  implement BGE-small embedding via **transformers directly** (mean-pool + L2
  normalise) so the baseline does not hard-depend on `sentence-transformers`,
  whose 3.x wheels may lag Python 3.13. Keep a venv for isolation.
- **Alternatives:** force a separate Python 3.11/3.12 env.
- **Evidence:** torch 2.8.0 + transformers 4.56.1 already import on 3.13 (✅).
- **Rationale:** fewer moving parts; avoids a second interpreter; embedding math
  is simple and reproducible.
- **Limitations:** must verify the model downloads/runs; measured in smoke test.
- **Status:** provisional (confirm after measuring embedding throughput).

---

### D-014 · 2026-11-28 (Step 2) · Conflicting-label duplicate policy = positive-wins
- **Decision:** when exact-text duplicates disagree on the binary label, collapse
  to one row with label = max (positive wins); keep the lexicographically
  smallest id. Resolve duplicates BEFORE splitting.
- **Alternatives:** drop all conflicting rows; majority vote; keep-first.
- **Evidence/rationale:** positives are extremely scarce (threat 0.30%); dropping
  or majority-voting would discard rare positive signal. Jigsaw had 6 conflicting
  groups (12 rows) — tiny, so the policy barely matters empirically but must be
  deterministic and documented.
- **Limitations:** biases very slightly toward positives; negligible at this scale.
- **Status:** finalized.

### D-015 · 2026-11-28 (Step 2) · A1 architecture — runner owns gold store; samplers get AcquisitionContext
- **Decision:** remove `GoldOracle` (exposed `_id_to_label`). The runner owns a
  `GoldLabelStore`; samplers receive only an `AcquisitionContext`
  (unlabeled ids, permitted features, own acquired history, budget,
  `request_label`). No store/label-map handed to samplers.
- **Evidence:** a reviewer read 700 hidden labels via `oracle._id_to_label`
  without spending budget.
- **Rationale:** correctness contract + leakage tripwire; store independently
  enforces budget and reconciles against sampler claims.
- **Limitations:** Python is not a sandbox — documented; behavioral isolation
  tests (mutate unacquired labels → trajectory unchanged) are the real guarantee.
- **Status:** finalized.

### D-016 · 2026-11-28 (Step 2) · Authorized Jigsaw source = public HF mirror of the ORIGINAL train split
- **Decision:** load Jigsaw from `tasksource/jigsaw_toxicity` (source='hf'),
  verified to be the ORIGINAL challenge train split (159,571 rows; prevalences
  match). Local Kaggle `train.csv` (source='csv') remains supported.
- **Rationale:** a public redistribution of the already-public competition train
  data; NOT a Kaggle-auth bypass. Uses the train split only; never the -1 test.
- **Limitations:** we depend on a third-party mirror — pin/verify row count and
  prevalences on load (done); treat text as untrusted.
- **Status:** finalized for Step 2.

### D-017 · 2026-11-28 (Step 2) · Primary metric = AP; failure accounting = rate + conditional + ITT
- **Decision:** AP primary; F1@0.5 secondary diagnostic only (not deployment-
  optimal). Report failure rate, conditional AP (successes), and ITT AP with a
  stated random-ranking fallback (theoretical E[AP] ≈ prevalence, kept out of
  raw model-metric fields).
- **Status:** finalized (supersedes any "F1 headline" language).

### D-018 · 2026-11-28 (Step 2) · Pin BGE revision 5c38ec7c…; CLS pooling confirmed
- **Decision:** pin `BAAI/bge-small-en-v1.5` to commit
  `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` (verified from local HF cache
  refs/main); default off "main". Confirmed/implemented pooling = **CLS**
  (first token), recorded in cache fingerprint + metadata.
- **Status:** finalized.

---

### D-019 · 2026-11-28 (Step 3A) · Duplicate conflicts: DROP (not positive-wins)
- **Decision:** drop entire conflicting-label duplicate-text groups before
  splitting (ambiguous ground truth). Non-conflicting duplicates collapse to one
  row (smallest id). `positive_wins` retained only to reproduce the Step-2 pilot.
- **Supersedes:** D-014.
- **Evidence/rationale:** reviewer guidance — don't guess a label for
  contradictory annotations; dropping is honest and the count is tiny.
- **Status:** finalized.

### D-020 · 2026-11-28 (Step 3A) · Split = 65/35, NO val (fold old val into test)
- **Decision:** the PROTOCOL split is pool 65% / test 35% with no separate
  validation set (primary study uses a fixed 0.5 threshold). The earlier ~5% val
  is folded back into test; new split fingerprint recorded. DatasetBundle.val is
  now optional.
- **Supersedes:** the Step-2 "carve val from test" implementation.
- **Status:** finalized. Step-2 pilot results kept + labeled as old-split.

### D-021 · 2026-11-28 (Step 3A) · Pin HF dataset revision d72c9a21…
- **Decision:** load the mirror at the exact resolved commit
  `d72c9a21492fe5db98cebb029f4fb0ec20e78e30`; record a dataset manifest
  (SHA-256 of ids/texts/labels). Mirror license tag apache-2.0 does NOT
  supersede original Jigsaw/Kaggle terms (recorded as a caveat).
- **Status:** finalized.

### D-022 · 2026-11-28 (Step 3A) · Content-addressed embedding cache; sparse hashing
- **Decision:** embedding cache validated on ordered ids + per-row text hashes +
  preprocessing + model/tokenizer revisions; stored without pickled objects;
  loaded `allow_pickle=False`; stale caches refused. HashingFeatures now returns
  SPARSE by default (the `.toarray()` densification is removed; `dense=True`
  opt-in). Corrects the earlier unfinished-sparse claim.
- **Status:** finalized.

### D-023 · 2026-11-28 (Step 3A) · Acquisition callback = plain closure (narrower interface)
- **Decision:** `make_context` passes a plain closure wrapping `reveal`, not the
  bound method, to avoid a `__self__ -> store` attribute path. Documented as
  in-process architectural isolation, NOT a sandbox; behavioral tests +
  peeking-sampler positive control are the real guarantee.
- **Status:** finalized.

### D-024 · 2026-11-28 (Step 3A) · Provenance recorded per run (commit + dirty + diff hash)
- **Decision:** every Step-3A result records git commit, dirty flag, diff hash
  (if dirty), and config/query/protocol/split/dataset/embedding fingerprints.
  Step-2 results' mislabeled commit is NOT rewritten; a provenance warning is
  added to the log instead.
- **Status:** finalized.

### D-025 · 2026-11-28 (Step 3A fix) · Callback closure must not capture the store
- **Decision:** `make_context`'s `request_fn` closes over the label dict +
  shared reveal state, NOT `self`/`self.reveal`. Previously it captured the
  bound method `self.reveal`, so `fn.__closure__[*].cell_contents.__self__`
  reached the store and its `pool_labels_for_analysis()` dump.
- **Evidence:** independent validation walked `__closure__` and dumped all
  labels; the old peeking test passed vacuously.
- **Fix:** closure captures only `_id_to_label`/`_revealed`/`_order`/`budget`;
  `reveal_calls` derived from `len(_order)`. Peeking positive-control test now
  asserts no reachable object is a `GoldLabelStore` or exposes the analysis dump.
- **Residual (documented):** the label dict itself is still reachable via a
  closure cell — in-process isolation is reduced-surface, NOT a sandbox. The
  behavioral mutation tests remain the guarantee.
- **Status:** finalized.

---

### D-026 · 2026-11-30 (Step 3B) · A1 features-only sampler interface
- **Decision:** samplers receive only a `SamplerFeatures` (ids + ID-aligned,
  read-only embeddings + public meta). `FrozenFeatures` (y_pool/y_test) is never
  passed; the context rejects any feature object exposing `y_pool`/`y_test`.
- **Status:** finalized.

### D-027 · 2026-11-30 (Step 3B) · A2 authoritative reconciliation
- **Decision:** the runner trains/evaluates from the GoldLabelStore's revealed
  record (not the sampler's self-report), and `reconcile()` fails loudly if
  reported ids/labels/order/uniqueness/budget disagree. Query similarity only
  orders candidates; no pseudo-positive becomes a gold training label.
- **Status:** finalized.

### D-028 · 2026-11-30 (Step 3B) · S2/S3 definitions frozen
- **Decision:** batch 25; cold start in frozen S1 query order until both classes
  seen; S2 = pure greedy exploit; S3 = 19 exploit + 6 uniform-random/batch;
  LR(balanced, C=1.0, max_iter=1000); checkpoints 100/250/500/1000; S2
  deterministic, S3 10 seeds/paraphrase. Frozen in PROTOCOL Step-3B addendum
  BEFORE examining results.
- **Status:** finalized.

### D-029 · 2026-11-30 (Step 3B) · Raw-artifact storage split
- **Decision:** commit `acquisition_histories.json` (full ordered ids + gold
  labels + checkpoint metrics, ~4 MB); gitignore `raw_trajectories.json` (adds
  55K-row test-score vectors per checkpoint, ~206 MB) as regenerable from
  histories + cached embeddings. Preserves A4 raw while keeping the repo sane.
- **Status:** finalized.

### D-030 · 2026-11-30 (Step 3B-1) · Jigsaw result = exploration NOT helpful (one dataset)
- **Decision/finding:** on Jigsaw `threat`, S3−S2 ITT AP @1000 is negative for
  all 3 paraphrases (−0.006 to −0.016); greedy is marginally better and finds
  more positives. Reported as a genuine single-dataset result; NO cross-dataset
  conclusion until Civil Comments + 20NG. Does not support the exploration /
  discovery-vs-quality hypothesis here.
- **Status:** recorded (finding, not a design decision).

---

### D-031 · 2026-11-30 (Step 3B) · S3 cold-start 19/6 fix
- **Decision:** S3 applies the 19-exploit/6-random split in BOTH phases incl.
  cold start (v1 took all 25 cold-start picks from query order). Status checked
  at batch boundaries. S2 unchanged (all 25 query-order cold start).
- **Evidence:** reviewer finding; v1 archived + DEVIATION.md.
- **Status:** finalized; verified by cold-start composition tests.

### D-032 · 2026-11-30 (Step 3B) · Two-level S3−S2 bootstrap
- **Decision:** replace the v1 seed-0-only CI with a two-level bootstrap:
  statistic = mean over 10 S3 seeds − deterministic S2, on shared paired
  stratified test resamples (2000), resampling seeds with replacement.
  Prevalence-adjusted AP for thinned datasets. Bootstrap at primary endpoint
  (budget 1000) only (cost).
- **Status:** finalized; tested.

### D-033 · 2026-11-30 (Step 3B) · Civil Comments + 20NG loaders/configs frozen
- **Civil:** google/civil_comments@f2970eb3 (CC0), 120k subsample, dedup,
  65/35, pool thinned to 0.3% (test natural), prevalence-adj AP @0.3%.
- **20NG:** sklearn fetch_20newsgroups, remove=(headers,footers,quotes), positive
  = 4 rec.* classes, 65/35, pool thinned to 1% (test natural), subtype metadata
  analysis-only, prevalence-adj AP @1%. SSL fixed via certifi.
- 3 frozen paraphrases each (hashed configs).
- **Status:** finalized.

### D-034 · 2026-11-30 (Step 3B-2) · FINDING: uniform-random exploration not helpful (3 datasets)
- **Finding:** across Jigsaw/Civil/20NG, S3−S2 @1000 shows no positive advantage
  with CI excluding zero for any paraphrase; significant effects are negative.
  Predeclared exploration-advantage criterion NOT met. Discovery-vs-quality
  trade-off NOT demonstrated (S3 found fewer positives and did not beat S2).
  Reported as a genuine negative result for *uniform-random* exploration.
- **Status:** recorded (finding).

---

### D-035 · 2026-11-30 (P0.1) · ITT fallback = reported-metric base rate
- **Decision:** `aggregate_runs(fallback_ap=...)`; fallback = test prevalence for
  ordinary AP, target pi for prevalence-adjusted AP. Fixes inflated Civil/20NG
  ITT (e.g. 20NG @100 0.250→0.180). Budget-1000 bootstrap unchanged.
- **Status:** finalized; regression-tested against saved records.

### D-036 · 2026-11-30 (P0.2) · Matched-control metric parity; prior Civil/20NG controls INVALIDATED
- **Decision:** `matched_composition_analysis(metric_fn=...)` applies ONE metric
  to the sampler and ALL controls (pos/neg-fixed too). Jigsaw ordinary AP;
  Civil/20NG prevalence-adjusted AP.
- **Consequence:** the earlier Step-3B-3 Civil/20NG "percentile 0 / harmful
  negatives" conclusion was a metric-mismatch artifact — WITHDRAWN. Corrected:
  greedy percentile ≈ 1.0 on most cells (selection helps, descriptive).
- **Status:** finalized; tested (metric-selection path + random-composition
  calibration test lands mid-percentile).

### D-037 · 2026-11-30 (P0.3) · SHA-256 CRN seed for matched controls
- **Decision:** `crn_seed(dataset,setting,budget,k,m)` via SHA-256 (not Python
  hash(), not method/acq-seed). Shared controls for equal (k,m). Raw draws +
  pos/neg-fixed draws + SEM/counts preserved. Reproducible across fresh
  processes (verified np.allclose).
- **Status:** finalized.

### D-038 · 2026-11-30 (P3) · Chung-STYLE anchor (natural prevalence), separate
- **Decision:** natural-prevalence (~8%) Civil random-labeling baseline, budgets
  200/500/1000 × 5 seeds, BGE+LR, macro-F1 + AP, clean train/eval partition,
  analytically SEPARATE from the primary thinned S2/S3 study. Explicitly
  Chung-STYLE, not a reproduction (data/labels/model/prevalence/split differ).
- **Status:** implemented; run pending anchor embedding.

### D-039 · 2026-11-30 (P2) · Headline wording corrected
- **Decision:** replace "consistent negative result" with the precise statement:
  no consistent exploration advantage; 3/9 comparisons favor greedy (CI excl 0);
  cross-dataset criterion met in neither direction; does NOT establish
  equivalence. Full-pool = reference, not ceiling. Stale "Step 3A in progress /
  S2–S4 not implemented" claims removed.
- **Status:** finalized.

---

### D-040 · 2026-11-30 (Workstream A) · FAST-LTS frozen defaults
- **Decision:** implement the proposal's FAST-LTS (query-seeded k-means +
  Thompson-sampling cluster bandit + LR proxy). Frozen where the proposal was
  silent: n_clusters=50; batch 25; budgets 100/250/500/1000; cold start in
  frozen query order until both classes seen (labels count to budget);
  Beta(1,1) per-cluster posteriors updated after each label; per-slot Thompson
  draw → argmax cluster → highest LR-scored unlabeled member (query-sim in cold
  start); exhausted clusters dropped from the draw; sampler seed drives Thompson.
  k-means fit on pool embeddings ONLY, cached predicate-independent.
- **Alternatives:** UCB bandit (LTS uses Thompson); per-batch (not per-slot)
  allocation; k∈{25,100}. Chose Thompson + per-slot + k=50 as defensible defaults.
- **Status:** finalized for the main comparison (ablations on k/allocation are
  optional future work).

### D-041 · 2026-11-30 · Workstreams B/C/D GATED pending authorization
- **Decision:** real-LLM teacher (B), exact Chung reproduction with Gecko/gemini
  (C), and CUAD download (D) are NOT executed before explicit approval of a
  teacher backend + dollar cap, model/data access, and download authorization.
  Offline, in-scope parts (FAST-LTS; Toxic Conversations adapted replication;
  CUAD loader scaffolding) proceed. See docs/IMPLEMENTATION_PLAN.md.
- **Status:** plan recorded; awaiting authorization.
### D-042 · 2026-12-06 · Request allowance vs scientific label budget; completion rule
- **Context:** the pre-registration §6 sized **7,500 as a LABEL budget** (500
  pilot + 3×1,000 S0 + 1,000 S2 + 3×1,000 FAST-LTS). The ledger now counts
  **API REQUESTS** (retries + smoke + failures included), which is a different,
  larger quantity. A call-count cap is also NOT a dollar cap.
- **Decision (clarification; scientific budgets UNCHANGED):**
  - The frozen scientific LABEL budgets are untouched: pilot 500; S0 3×1,000;
    S2 1,000; FAST-LTS 3×1,000 (teacher). Chung: 5×1,000 train + 2,000 eval.
  - A SEPARATE **request allowance** = labels + smoke (≤20) + a retry reserve is
    recorded and must be explicitly authorised. **PROPOSED (NOT AUTHORISED):**
    teacher ≈ **7,900 requests**, Chung arm A ≈ **7,370 requests** (≈5% retry
    reserve over the label demand). These are proposals for the team to approve.
  - A separate **dollar cap** with a pinned price table and a 0.9 effective-cap
    margin. **Worst-case cost (UTF-8-byte input bound, 16 output tokens, thinking
    disabled; pinned prices; NOT measured):**
    | model | teacher (≈7,900 req) | Chung A (≈7,370 req) |
    |---|---|---|
    | gemini-2.5-flash | ~$5.95 | ~$5.14 |
    | gpt-4o-mini | ~$2.89 | ~$2.50 |
    A **$10** authorised cap (×0.9 margin = $9 effective) covers the Gemini
    worst case for a single arm's allocation. Typical (~300-token) prompts cost
    ~1/8 of the worst case.
  - **Completion rule (fixed run order):** pilot → S0 → S2 → FAST-LTS (seeds
    0,1,2). An arm whose trajectory is interrupted by the request/dollar cap, a
    cost anomaly, or the content circuit breaker is recorded **`incomplete`** and
    its result is NOT reported as a shorter-budget experiment. The cap is NEVER
    silently raised; a resume requires the SAME allocation (immutable params) and
    a written extension that creates a NEW allocation record.
- **Status:** clarification recorded; request allowance + dollar cap are
  PROPOSALS awaiting team authorisation. No live call made.

### D-043 · 2026-11-28 · Live-execution-readiness corrections (audit of commit 0b12e136)

- **Context:** an audit of commit `0b12e136` returned **FAIL for live-provider
  readiness** with 10 corrections. None change the frozen science (FAST-LTS /
  S0–S3, oracle histories, CUAD v2, paraphrases, positive kinds, hypotheses,
  statistical thresholds, or the scientific LABEL budgets). No live call made.
- **Decisions (infrastructure only):**
  1. **Allowance ≠ labels** (reaffirms D-042): the request allowance is a
     separate, authorised quantity the ledger enforces; it can exceed the LABEL
     budget without changing it. Tested in `test_live_readiness_runners.py`.
  2. **Frozen teacher order** is a single source of truth
     (`FROZEN_ARM_ORDER = S0_random → S2_greedy → FAST_LTS`) driving the run
     loop; pilot/smoke are gates that precede it; one shared allocation/ledger
     makes accounting cumulative across arms and resumes.
  3. **Both smoke gates repaired.** A smoke PASS now REQUIRES `finish_ok` (every
     finish reason ∈ {STOP}), composition, parse-all, no safety blocks, thinking
     tokens = 0, usage metadata present, and a reconciling ledger. The smoke
     record stores a `config_hash`; a prior smoke is NOT reusable after any
     relevant setting (prompt/model/limits/allocation) changes. The main study
     refuses to start without a passing, current smoke (both runners).
  4. **No infra error → scientific label.** A transient outage that does not
     clear within the bounded backoff raises `TransientExhaustedError` (ABORT);
     a permanent error aborts immediately; neither fabricates a negative. Every
     attempted request is counted. Content failures remain distinct.
  5. **Persistent circuit breaker.** Breaker counters/trip live in the durable
     allocation ledger; a restart does not reset them; a failure sequence
     spanning processes trips at the frozen threshold; provider outages stay
     distinct from content failures.
  6. **Ledger reconciliation.** Per-reservation states RESERVED / COMMITTED /
     UNCERTAIN; `recover_stale_reservations()` (explicit, on `--resume`) keeps a
     conservative charge for UNCERTAIN (no silent refund); `reconcile()` reports
     the breakdown with a documented procedure; resume never resets or raises
     caps.
  7. **Interruption/recovery** in both runners: distinct COMPLETE / INCOMPLETE /
     ABORTED statuses (exit 0 / 5 / 6), completed arms preserved incrementally;
     a cap-interrupted arm is never presented as a completed shorter-budget run.
     Verified by dry-run (a cap trip during S2 preserved the completed S0 arm)
     and automated Chung interruption tests.
  8. **Independent cache/usage accounting** reported from the ledger snapshot; a
     cache hit is not a new request; counts reconcile with the ledger.
  9. **`google-genai` pinned as an ACTIVE dependency**; legacy
     `google-generativeai` fallback removed; an absent SDK or unsupported model
     fails closed.
- **Status:** all 10 implemented; dry-runs COMPLETE; request allowance + dollar
  cap remain PROPOSALS (teacher ≈7,900 / Chung ≈7,370 requests; $10 cap) awaiting
  team authorisation. No live call made.

### D-044 · 2026-11-28 · Execution-integrity corrections (audit of commit ce8305b)

- **Context:** an independent audit of `ce8305b` returned **PASS WITH CHANGES**
  (live execution still unauthorized), listing exactly-once ledger defects, a
  missing allocation run lock + recovery, crash-status gaps, over-permissive
  smoke/pilot/main gates, and a cache that could feed stale or failed labels.
  Execution-path only; no science changed; no real API call.
- **Decisions (infrastructure only):**
  - **A — exactly-once ledger.** `commit()` validates the reservation state
    BEFORE mutating: unknown id and duplicate commit raise `LedgerError` and
    change nothing; a late response for an UNCERTAIN reservation records a
    `late_response_after_uncertain` event and does NOT re-charge; only
    RESERVED→COMMITTED increments counters/charges. `mark_uncertain()` gets the
    same guard. `reconcile()` adds and `assert_invariant()` enforces
    `reserved == committed + uncertain + open`.
  - **B — one runner per allocation.** New `AllocationRunLock` (O_EXCL lock file
    with pid + start time; refused if the holder pid is alive, reclaimed only if
    dead). Both runners hold it for the whole real run and call
    `recover_stale_reservations()` once under it, recording the count. Recovery
    is conservative (RESERVED→UNCERTAIN, charged, never refunded). The
    `--resume` wording was removed; restart is cache-replay with unflushed labels
    re-requested and charged (documented, not claimed as exact continuation).
  - **C — status integrity.** `StatusFile` writes `RUNNING` before the first
    request (a new attempt overwrites a stale COMPLETE; a forced kill leaves
    RUNNING); `guard()` turns any uncaught exception into `CRASHED` with the
    phase + exception, then re-raises. A persisted breaker trip now raises
    `CircuitBreakerTripped` (an INCOMPLETE stop) on `reserve()`. Chung reports
    valid-seed count and is COMPLETE only if all 5 seeds are valid, else
    `COMPLETE_WITH_EXCLUSIONS` with reasons. Missing teacher–oracle endpoints and
    single-class cases record an explicit `*_reason`, never a silent `None`.
  - **D — gates.** Smoke is EXACTLY `--smoke 20` (10 gold positives + 10 hard
    negatives); 2/19/21 refused; composition requires 10+10 and 20 real requests
    with no cache substitution. The pilot requires a passing current smoke; the
    main run requires a passing current smoke AND a COMPLETED real pilot for the
    same config hash (no performance threshold added). A real backend requires
    `--request-allowance` typed explicitly and a clean tree.
  - **E — cache + config identity.** New `provider_config_fingerprint` (model,
    template id, prompt-text hash, temperature, max_chars, max_output_tokens,
    safety settings, thinking config, installed SDK version, SHA-256 of
    `client.py` and `prompts.py`) is the cache key; the cache file is scoped by
    allocation id. A cached `ok=False` is never served (re-requested); smoke
    bypasses the cache. `config_hash` includes the fingerprint + git commit and a
    real run refuses a dirty tree. `google-genai` is pinned to an EXACT version.
- **Status:** all corrections implemented; full suite 262 passed / 1 skipped;
  perfect-mock gate 4/4; both dry-runs COMPLETE with the invariant holding. A
  separate 20-request smoke-only authorization manifest
  (`docs/SMOKE_AUTHORIZATION_MANIFEST.md`) is PROPOSED. No live call made; the
  reviewer verifies evidence independently.

### D-045 · 2026-11-28 · Phase handoff + phase-specific authorization (audit of commit b802a3e)

- **Context:** the audit of `b802a3e` passed the FIRST smoke in isolation but
  FAILED the complete smoke→pilot→main study: a pilot writer/gate field mismatch
  (`run_status` vs `status`), a compat hash entangled with allocation id + git
  commit (so writing a result could invalidate the smoke — a clean-tree
  deadlock), None-valued token usage billed as zero, and no enforceable
  phase-level authorization. Execution-path only; no science changed; no live
  call.
- **Decisions (infrastructure only):**
  - **§1 one record schema.** `runner_support.write_pilot_record` /
    `write_smoke_record` are the single authoritative writers; the main gate
    (`gate_pilot_record_for_main` → `verify_upstream_pilot`) reads the SAME
    `run_status`/`n_labels` fields. A completed 500-label pilot is accepted;
    incomplete/crashed/invalid/499-label records are rejected.
  - **§2 compat vs allocation.** `compat_hash` = SCIENTIFIC/provider identity
    (model, prompt-text hash, paraphrase, temperature, truncation, max output
    tokens, safety, thinking, SDK version, SHA-256 of the execution-path source
    files). It EXCLUDES allocation id, dollar cap, request allowance and git
    commit. Allocation identity (id/phase/allowance/cap/model) governs spending;
    the git commit is recorded separately for provenance. Caches stay
    allocation-scoped.
  - **§3 immutable phase.** `phase` ∈ {smoke, pilot, main} is a ledger IMMUTABLE
    field; reopening an allocation with a different phase raises
    `AllocationMismatch`. A smoke allocation can never run the pilot/main; an
    allocation cannot be upgraded by changing CLI parameters.
  - **§4 phase manifests.** A real run loads a per-allocation authorization
    manifest (phase, allocation, provider/model, allowance, dollar cap, approver,
    approval date, compat, upstream reference) and validates it against the CLI,
    ledger and requested phase BEFORE dispatch. A smoke-only manifest cannot
    authorize a pilot/main. A placeholder/empty approver is treated as NOT
    approved; a manifest is never approved merely because the tool generated it.
  - **§5 handoff.** `--smoke-allocation-id` / `--pilot-allocation-id` reference
    the upstream record; the pilot verifies the smoke PASSED + matching compat +
    phase `smoke` + a clean smoke ledger (20 committed / 0 uncertain / 0 open /
    invariant OK); the main verifies the pilot is COMPLETE + phase `pilot` +
    exactly 500 labels + matching compat + a validated smoke reference. No
    performance threshold.
  - **§6 clean-tree fix.** The clean-tree gate now checks only RELEVANT files
    (`src/**/*.py`, `scripts/*.py`, `configs/*`, `requirements.txt`,
    `docs/PREREGISTRATION.md`); generated outputs/caches/ledgers/`__pycache__`
    and lock files are gitignored, so writing a result never deadlocks the pilot.
    A porcelain-parsing off-by-one (a leading-space strip) was fixed. Editing the
    teacher client dirties the relevant tree AND changes compat_hash.
  - **§7 missing usage.** Gemini/OpenAI parsers now treat absent OR None-valued
    required token counts as MISSING usage → the ledger charges the full
    conservative reservation and a smoke with such a response fails.
  - **§8 operational split (PROPOSED — NOT AUTHORISED).** Teacher 7,900 → smoke
    20 / pilot 525 / main 7,355; Chung 7,370 → smoke 20 / main 7,350. Each phase
    gets its OWN immutable allocation + dollar cap. Scientific label budgets
    (pilot 500, main 7,000) UNCHANGED.
- **Status:** all corrections implemented; full suite 276 passed / 1 skipped;
  gate 4/4 (+5 SDK-gating); both dry-runs COMPLETE; a genuine offline stub-
  provider end-to-end proves the 9-step handoff + the extra rejection cases.
  Per-phase manifests remain PROPOSED/awaiting human approval. No live call.

### D-046 · 2026-11-28 · Production execution-path corrections (audit of commit 6f509e5)

- **Context:** the first live smoke passed in isolation but the full
  smoke→pilot→main chain FAILED: an incomplete compat fingerprint, the Jigsaw
  smoke running OUTSIDE the allocation run lock, a non-crash-safe smoke, chain
  gates that trusted embedded summaries, and a model-version provenance defect
  (the configured id was substituted for the observed version). Execution-path
  only; no science changed; no live call.
- **Decisions (infrastructure only):**
  - **§1 compat fingerprint completed.** `EXECUTION_PATH_FILES` now includes both
    runner scripts + `configs/queries_jigsaw_threat.yaml`; `compat_hash` adds the
    ACTUAL query-paraphrase TEXT hash (not just the ID) and the frozen BGE
    embedding identity (model id + pinned revision + pooling). Before pairing,
    `verify_oracle_query_provenance` confirms the teacher's query text matches the
    oracle's authoritative historical config: the study `summary.json`'s recorded
    `query_config_sha256` (d97ffd21…) equals the current frozen YAML's hash, and
    `q1_plain`'s text in that YAML equals the teacher's query text — never an
    ID-only match or an invented hash. Git commit stays provenance-only.
  - **§2 smoke under the run lock.** The teacher runner now acquires the exclusive
    allocation run lock and runs stale-reservation recovery BEFORE the smoke
    branch (matching the Chung runner), so a second simultaneous runner is refused
    and recovery is conservative.
  - **§3 crash-safe smoke (both runners).** The smoke uses `StatusFile`:
    RUNNING + passed=false before the first request; PASSED only when every
    criterion holds; FAILED on an evaluated miss; CRASHED (via guard) on an
    unexpected exception. `write_smoke_record` no longer infers success from
    composition — `passed` must be explicit. `verify_upstream_smoke` requires BOTH
    `run_status==PASSED` and `passed==true`.
  - **§4 full-chain revalidation against LIVE ledgers.** The pilot/main gates
    reopen the GENUINE smoke ledger from disk (not an embedded summary), validate
    allocation + phase identity, matching compat, PASS status, 20 committed / 0
    uncertain / 0 open / invariant OK and 20 valid item responses, and the main
    gate INDEPENDENTLY revalidates the referenced smoke (a fabricated
    `validated=true` alone is rejected).
  - **§5 observed model version.** `RawCallResult.model_version` now flows through
    `CallResult`, the cache, smoke rows and records. Smoke PASS requires a single
    NONEMPTY observed version across all valid rows that is compatible with the
    configured id; mixed/missing versions fail the smoke.
  - **§6 real `main()` e2e.** `tests/test_runner_main_e2e.py` drives the actual
    `run_teacher_arm.main()` and `run_chung_replication.main()` with a stub
    provider + tiny synthetic fixtures, exercising the real gates/lock/ledger/
    record-writers/phase logic through the complete handoff + refusals + a crash.
  - **§7 actual pinned SDK.** `google-genai==1.75.0` installed;
    `tests/test_gemini_sdk_real_types.py` builds genuine `GenerateContentConfig`
    / response / usage types and checks STOP/SAFETY/MAX_TOKENS/missing-usage/
    None-counts/model-version offline. Under `REQUIRE_LIVE_GATE=1` a missing SDK
    FAILS (not skips).
  - **§8 smoke allowance options (PROPOSED, NOT AUTHORIZED).** 20 items always;
    request allowance Option A = 20 (no retry headroom) or Option B = 24 (≤4
    retries). Both honor the pre-request spending enforcement; worst-case 20 req
    ≈ $0.015, 24 req ≈ $0.018 (≤ $0.90 effective cap).
- **Status:** full suite 295 passed / 2 skipped (opt-in CUAD BGE test; SDK-absent
  fail-closed test N/A now the SDK is installed); perfect-mock gate 4/4 + 7
  actual-SDK tests; both dry-runs COMPLETE. No live call. Live spending/scientific
  authorization NOT self-certified.

### D-047 · 2026-11-28 · Smoke acceptance + retry consistency (audit of commit 9a37688)

- **Context:** the offline implementation passed, but `smoke_pass()` and
  `_assert_clean_smoke_ledger()` DISAGREED on whether a legitimately-recovered
  21-request smoke is valid; per-attempt provenance was missing; model-version
  acceptance used broad prefix/"stub"/"mock" matching; and a missing-ledger
  fallback could validate from an embedded summary. Execution-path only; no
  science changed; no live call.
- **Frozen smoke retry policy (§1, implementation decision — NOT spend
  authorization):** exactly 20 distinct items (10 gold-pos / 10 hard-neg);
  proposed allowance 24 actual requests incl. retries (20-request option kept, 24
  recommended); a recovered transient OR recovered unparseable/content response
  may be accepted (the content recovery is reported); a safety block on ANY
  attempt (even if later retried) FAILS; any thinking-token usage contrary to the
  frozen config FAILS; permanent failures abort; no request/dollar cap may be
  exceeded; provider errors are never turned into negative labels.
- **Decisions (infrastructure only):**
  - **§2 one authoritative rule.** `validate_smoke_acceptance()` is THE single
    validator used by final smoke acceptance AND pilot/main upstream
    (re)validation in BOTH runners. It enforces all 14 conditions (20 distinct
    ids; 10/10 gold; valid final label per item; ≥1 request per item;
    20 ≤ committed ≤ immutable cap; committed == reserved; 0 uncertain; 0 open;
    invariant; committed == Σ per-item attempts; no cache substitution; valid
    final finish reason + usage; no safety block / thinking tokens in ANY
    attempt; exact model-version policy) against the REOPENED live ledger. This
    resolves the 20-vs-21 disagreement: a recovered 21-request smoke is accepted
    iff committed == Σ attempts ≤ cap and all other checks hold.
  - **§3 per-attempt provenance.** `BudgetedTeacher.label_with_attempts()` returns
    an ordered attempt history per item (index, category = valid/content/
    transient/permanent, reservation id, ok, finish reason, safety-block, usage
    presence, in/out/thinking tokens, model version, error). The final accepted
    attempt sets the item's label; earlier recovered failures are preserved;
    Σ attempts reconciles with committed requests; a safety block on any attempt
    disqualifies.
  - **§4 exact model-version acceptance.** `version_accepted()` removes all
    prefix/substring exemptions in real mode: accept iff the observed version
    EXACTLY equals the configured model OR is in the manifest's immutable
    `accepted_model_versions` allowlist (now a REQUIRED manifest field that must
    include the configured model). Stub/mock versions are accepted ONLY in
    explicit network-free test_mode. `require_approved_model_version()` halts
    pilot/main on an unapproved observed-version change.
  - **§5 no missing-ledger fallback.** A real smoke record WITHOUT a `ledger_path`
    is invalid; the gate reopens the genuine ledger and rejects missing/deleted/
    corrupt/allocation-mismatch/phase-mismatch/cap-mismatch/invariant-failure —
    never validates from the embedded summary.
  - **§6 Chung smoke manifests** (`docs/manifests/chung_mteb_smoke*.json`),
    same phase-authorization format, with the exact-version policy and NOT
    APPROVED placeholders that fail closed.
  - **§8 two allowance options** (20 / 24) carried in the manifests; 24
    recommended. Worst-case 24-request Gemini spend ≈ $0.018 (jigsaw) / $0.017
    (chung), ≤ the $0.90 effective cap.
- **Status:** full suite 320 passed / 2 skipped (opt-in CUAD BGE; SDK-absent N/A);
  perfect-mock gate 4/4 + 7 real-SDK tests; real `main()` 21-request smoke unlocks
  a pilot (teacher) and smoke→main (Chung) proven offline. No live call.

### D-048 · 2026-11-28 · Label provenance + model identity (audit of commit bee60ee)

- **Context:** three confirmed defects. (1) Smoke acceptance trusted per-item
  attempt COUNTS, so a saved record could drop a safety-blocked attempt while
  keeping `n_requests`. (2) Model identity was checked only on the smoke, so a
  foreign provider `model_version` mid-pilot/main/Chung would feed labels
  downstream. (3) `verify_upstream_smoke` read `rec["test_mode"]`, `call_cap` and
  accepted that a mock record could stand in. Execution-path only; no science
  changed; no live call.
- **Decisions (infrastructure only):**
  - **§1 attempt ↔ ledger reconciliation.** The ledger now persists durable
    per-reservation metadata at commit (finish reason, safety block, usage,
    model version, category). `validate_smoke_acceptance` requires per item
    `n_requests == len(attempts) ≥ 1`, sequential attempt indices, nonempty and
    globally-unique reservation ids that exist and are COMMITTED in the reopened
    allocation ledger, **set equality** between recorded attempt ids and committed
    ids (no unattributed commit, no missing attempt), and cross-checks safety /
    finish-reason / model-version against the ledger's own metadata. A record that
    deletes or flips a blocked attempt is rejected. Retry policy unchanged.
  - **§2 frozen model-identity policy.** `BudgetedTeacher` enforces the configured
    model plus the manifest's immutable `accepted_model_versions` on **every
    provider response** (parseable or not, blocked or not, first attempt and retry
    each, as it arrives) and on every cached label, raising
    `ModelVersionRejected` before anything is cached, returned, trained on or fed
    to a sampler. Test-mode stubs are accepted only when the trusted harness says
    so. The pilot records ABORTED (offending version, phase, partial counts); the
    main arms and Chung record ABORTED with the same fields. Observed version
    counts are preserved in pilot/main/Chung output. A first-pass validation
    caught two gaps (gate skipped unparseable/blocked responses; only the last
    retry version inspected); both were fixed and re-validated.
  - **§3 trusted validation.** `verify_upstream_smoke` takes `real`, `backend`,
    `configured_model`, `expected_call_cap` and `accepted_model_versions` from the
    caller and never from the record. A real run requires the live ledger,
    derives `call_cap` from the reopened ledger and confirms it equals the
    authorized manifest cap, and requires the record backend and model to match
    the approved identity. Backend is now part of `compat_hash`. A mock smoke
    cannot unlock a real pilot.
- **Status:** see the completion report for test counts and evidence. No live
  call. Authorization remains unapproved.

## D-049 (2026-12-07): per-item teacher evidence, provider-free replay, partition-sensitivity reporting
- **Decision:** before any real pilot/main/Chung run the runners record an ordered, hash-chained, fsync'd per-item trajectory (gold in a separate sidecar) and
  `scripts/replay_teacher.py` regenerates every reported number without a provider (`docs/TEACHER_EVIDENCE_AND_REPLAY.md`). Acquisition order, labels, algorithms,
  queries, budgets and metrics are unchanged; the pilot report now comes from one shared function (`src/teacher/replay.py::pilot_report_from_rows`).
- **Execution-path files changed:** `scripts/run_teacher_arm.py`, `scripts/run_chung_replication.py`, `src/teacher/runner_support.py` (adds `trajectory.py`/`replay.py`
  to the compat-hash file list) and new `src/teacher/trajectory.py`, `src/teacher/replay.py`. The compat hashes therefore CHANGED; the earlier smoke evidence is stale and was recomputed.
- **FAST-LTS reproduction claim corrected (no code change to FAST-LTS/k-means):** committed Civil FAST-LTS numbers reproduce only by replaying the saved k-means partition. A refit is
  reported as PARTITION-SENSITIVITY, or DIFFERS when a sign / excludes-zero flag changes; the 0.03 tolerance with skipped booleans was removed. FAST-LTS CIs are conditional on the saved partition.
- **Status:** no live call; all manifests remain NOT_APPROVED; smoke authorization is a separate human decision.

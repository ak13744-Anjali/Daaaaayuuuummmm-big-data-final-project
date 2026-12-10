# LITERATURE MATRIX

**Project:** Query-Guided Adaptive Sampling for Rare-Positive Semantic Filters
**Date:** 2026-11-28 · **Stage:** Step 1

**Verification legend**
- ✅ **Verified** — claim read directly from the primary-source PDF/text this session.
- 🟡 **Metadata-only** — abstract / README / search snippet only; body not fully read.
- ⚪ **Unverified** — not accessed this session; do not cite specific numbers.

All page/table/section references below were located by full-text search of the
downloaded PDFs (`<scratch>/chung.txt`, `<scratch>/lts.txt`) unless marked otherwise.

---

## Core papers

### P1 — Chung et al., *100x Cost & Latency Reduction* (SIGMOD 2026) ✅
arXiv:2603.15970 (v6) · DOI 10.1145/3802002 · authors incl. Chung, Özcan,
Halevy, Papakonstantinou (Google).

| Aspect | Verified detail | Evidence |
|---|---|---|
| Proxy model | Embedding + **Logistic Regression**, trained on ~**200** examples labeled by **gemini-2.5** | ✅ body text |
| Embeddings | **Gecko** `text-embedding-005`; embedding/dim studied in §5.6 | ✅ |
| Pipeline | Embed → sample+label by LLM → LR train → if `|τ(M_LLM) − τ(M_P)| ≤ t` use proxy, else **fall back to LLM** (Def. 4.1, Fig. 1) | ✅ |
| Default sampler | **Random** (stratified AL is far too slow, see below) | ✅ |
| Imbalance fix | **Weighted training** is the default/most stable; downsampling, bootstrapping, SMOTE also considered; SMOTE only if too few minority examples | ✅ |
| Imbalance is mild | Imbalance ratios: Toxic Conversations **11.61**, Emotion 9.37, California Housing 6.71, Amazon-10k 4.69, Banking77 3.03, Tweet Sentiment 2.21, FEVER 1.00 (Table 3) → "at most ~12:1" is accurate | ✅ |
| Sampling overhead | For 1000 samples from Toxic Conversations (52K rows): Random **1×**, Top-K **43,761×**, AL(Stratified) **51,639×** (Table 10) | ✅ |
| Needle-in-haystack | On IR sets (SciFact γ=1.1, FIQA 2.6, SCIDOCS 4.9), balanced training is **"near impossible"**; system falls back to LLM | ✅ |
| Scale | Extended Amazon reviews benchmark = **10M rows**; >100× cost/latency reduction headline | ✅ |
| Quality metric | Proxy quality judged relative to LLM; fallback decided on **training-sample** accuracy/F1 | ✅ |

**Open issues the paper itself leaves (relevant to us):** finding rare positives
(their fixes *rebalance labels already in hand*, none *discovers* positives);
reliability of proxy-quality estimates when the sample holds few positives.

> Note: the handout attributed the "needle-in-a-haystack open problem" to §6.2.
> In the PDF, §6.2 ("Proxies for other AI Query Operators") discusses extending
> proxies to AI.CLASSIFY etc.; the explicit "near impossible / fall back"
> framing for extreme selectivity appears in the IR-benchmark discussion (§5.3
> region). We cite the verified location, not the handout's.

---

### P2 — Barbosa et al., *LTS: Learn to Sample* (SIGMOD 2025) ✅
arXiv:2504.21211 · DOI 10.1145/3725256 · code: github.com/VIDA-NYU/LTS

| Aspect | Verified detail | Evidence |
|---|---|---|
| Problem | Wildlife ads; **<51K relevant of ~1M ads** (~5%); random labeling "unlikely to give good classifiers" | ✅ |
| Method | Cluster once → **Thompson-sampling** bandit picks cluster → within cluster prefer positively-labeled / model-predicted-positive rows → **GPT-4** labels → **BERT (bert-base-uncased)** retrained each round → repeat until budget | ✅ |
| Why Thompson | Chosen over UCB; cited empirical MAB evidence | ✅ |
| Baselines | RS (random), KBS (keyword-based), ACTL (small-text coreset AL on BERT) | ✅ |
| Results (text F1) | Leather LTS **0.816**, Shark LTS **0.855**, Animal LTS **0.872**; accuracy up to ~0.928–0.946 | ✅ (results table) |
| Cost | Labeling ≈ **$40/task** (2,000–4,000 GPT-4 calls, ~2¢ each) vs. labeling the whole set with GPT-4 ≈ **$320 (shark), $3,350 (leather), $14,000 (animal)** | ✅ |
| Design intent | Built for **offline triage running for hours**, not interactive queries | ✅ (consistent w/ handout) |

**Bottleneck relevant to us:** per-round **BERT retraining** is the expensive
inner loop. Swapping in an embedding + logistic-regression proxy is exactly the
"milliseconds not minutes" idea; the trade-off (accuracy / sample efficiency) is
untested and is a candidate contribution.

---

## Highly relevant supporting papers

### P3 — SEALS, Coleman et al. (AAAI 2022) ✅ (abstract+body snippets)
arXiv:2007.00077. Restricts the candidate pool each round to **nearest
neighbours of the currently labeled set** instead of scanning all unlabeled
data. For rare classes, AL/search matches full-supervision average precision
with as little as **0.31%** of labels. Datasets: ImageNet, Goodreads spoilers,
OpenImages. **Limitation for us:** neighbourhood search is *local* — can miss
positive modes never seeded, which motivates diversity/exploration controls.

### P4 — AnchorAL, Lesci & Vlachos (NAACL 2024) ✅ (abstract+body snippets)
arXiv:2404.05623 · aclanthology 2024.naacl-long.467. Each round picks
class-specific **anchors** from the labeled set and retrieves a **fixed-size
subpool** of similar unlabeled items; AL then runs on the subpool. Dynamic
anchors promote class balance and **discovery of new minority clusters**;
reduces runtime hours→minutes. Directly relevant to "don't over-concentrate on
obvious positives."

### P5 — Attenberg & Provost, *Why Label When You Can Search?* (KDD 2010) ⚪
Not re-fetched this session. Known thesis: under extreme imbalance, **active
search** (guided search for positives) beats conventional uncertainty-based
active learning. Cite the thesis only at the level of this well-known summary;
do not attribute specific numbers without reading the PDF.

### P6 — SUPG, Kang et al. (PVLDB 2020) ✅ (abstract) 🟡 (body)
PVLDB vol13 p1990. Approximate selection with **statistical precision/recall
guarantees** given a limited oracle budget; separates "good classifier metric"
from "trustworthy selection result." Core for any **trust/fallback** claim
(direction C) even though our main thrust is direction B.

### P7 — UQE, Dai et al. (NeurIPS 2024) 🟡
arXiv:2407.09522. Universal Query Engine over unstructured data; proxy-based
query execution with sampling/optimization. **This is the proxy idea Chung et
al. build on** — important for related-work framing, less so for our algorithm.

### P8 — Chapelle & Li, *Empirical Evaluation of Thompson Sampling* (NeurIPS 2011) ⚪
Background for the bandit used by LTS. Cite as the Thompson-sampling reference.

---

## Additions in Step 1.5 (verified from primary abstracts)

These four works directly affect our **novelty claims** and **baseline choice**
(revised question: *positive discovery vs. downstream proxy quality*). Only
abstract-level claims are recorded; bodies not fully read ⇒ 🟡.

### P9 — PROBE, Zhao et al. (arXiv:2611.01454, v2, cs.DB, Nov 2026) 🟡 abstract
*Learned Proxy-Based Execution for Highly Selective Multimodal Semantic Queries.*
- **Directly overlaps our problem.** Proxy-based execution for **highly selective**
  semantic queries: **selectivity-adaptive sampling to discover rare positives**,
  a lightweight proxy, then **residual correction + homogeneity smoothing over a
  similarity graph**, calibration on a **separate calibration sample**, and
  LLM routing that optimises an **estimated-F1 vs. cost** trade-off.
- Verified numbers (abstract): on SemBench / LRO-Bench with positive rates **as
  low as ~2.17×10⁻⁵**, reports geometric-mean **F1 0.762** vs **0.797** for
  exhaustive LLM, at **4.87× geomean (max 9.3×) speedup**.
- **Implication for us:** this is concurrent work (Nov 2026) that already does
  selectivity-adaptive rare-positive discovery + proxy + calibrated routing. It
  **reduces our novelty space**: we must position our study as an *empirical
  discovery-vs-quality characterisation with a lightweight LR proxy*, cite PROBE
  as closely related concurrent work, and **not** claim adaptive rare-positive
  sampling as new. Its separate calibration sample also reinforces our
  budget-accounting rule (Part B.1).

### P10 — Cormack & Grossman, "autonomous"/AutoTAR CAL (arXiv:1504.06868, 2015) 🟡 abstract
**Name correction:** the handout labels 1504.06868 "AutoTAR"; the paper's actual
title is *"Autonomy and Reliability of Continuous Active Learning for
Technology-Assisted Review."* "AutoTAR" is the community nickname for the
tuning-free **Continuous Active Learning (CAL)** method it describes.
- **Verified (abstract):** enhances CAL by removing topic/dataset-specific tuning
  so the only user input is a short **query / topic description / single relevant
  document** plus ongoing relevance feedback; retrieves and reviews until nearly
  all relevant docs are found. Beats prior CAL on legal sets, Reuters RCV1-v2,
  TREC-6 AdHoc, TREC-2002 filtering.
- **Implication:** CAL/AutoTAR is **exactly baseline #3** (greedy
  relevance-feedback with a lightweight proxy seeded by a query). It is a
  long-established method ⇒ our "greedy relevance feedback" baseline is **not
  novel**; it is a faithful reimplementation of a 2015 TAR technique. Must cite.

### P11 — OASIS, Zou et al. (arXiv:2611.24518, cs.DB, Nov 2026) 🟡 abstract
*Towards Online Adaptive LLM-based Semantic Filtering.*
- **Verified (abstract):** combines a **query-agnostic document-similarity prior**
  (an offline **navigating spread-out graph, NSG**, over embeddings) with
  **query-adaptive online learning**: trains a query-conditioned **graph
  attention network** via semi-supervised node classification, uses
  **density-aware active learning** with **early stopping**, and an
  **adaptively sized calibration set**. Reports **1.75×–5.42×** online-latency
  reduction and **35%–75%** fewer LLM-processed documents at accuracy ~0.9 vs
  SOTA.
- **Implication:** another concurrent (Nov 2026) adaptive semantic-filter system.
  It couples a query-agnostic prior with query-adaptive sampling — conceptually
  near our "query-guided + adaptive" hybrid, but with a GAT proxy + graph prior.
  Reinforces that the **hybrid idea is not novel**; our angle is the
  *lightweight-proxy, discovery-vs-quality* empirical study, not a new system.

### P12 — Jiang et al., *Efficient Nonmyopic Active Search* (ICML 2017, PMLR v70 jiang17d) 🟡 abstract
- **Verified (abstract/snippets):** active search = identify as many members of a
  class as possible under a budget. Proves active search is **hard to approximate**
  (no poly-time constant-factor policy), derives the Bayesian-optimal policy, and
  gives an **efficient nonmyopic approximation that trades off exploration vs
  exploitation with no tuning parameters**; also studies the batch setting.
- **Implication:** the theoretical anchor for our revised question's
  "**exploration-balanced**" framing (baseline #4, reserved random exploration).
  It supports the hypothesis that pure greedy positive-maximisation can be
  suboptimal, motivating exploration — but it optimises *positives found*, not
  *downstream proxy F1*, which is precisely the gap our study probes.

---

## Secondary / context (cite carefully, mostly ⚪ unless noted)

| Ref | Role | Status |
|---|---|---|
| NoScope (Kang, PVLDB 2017) | proxy models over video queries | ⚪ |
| Probabilistic Predicates (Lu, SIGMOD 2018) | proxy predicate acceleration | ⚪ |
| TASTI (Kang, SIGMOD 2022) | embedding clusters shared across queries | ⚪ |
| LOTUS semantic operators (Patel, PVLDB 2025) | model cascades w/ accuracy guarantees | ⚪ |
| BARGAIN / "Cut Costs Not Accuracy" (Zeighami) | guaranteed LLM data processing | ⚪ |
| FrugalGPT (Chen, TMLR 2024) | LLM cost cascades | ⚪ |
| Active Testing (Kossen, ICML 2021) | sample-efficient evaluation | ⚪ |
| Gilardi et al. (PNAS 2023) | ChatGPT vs crowd annotation quality | ⚪ |
| He & Garcia (IEEE TKDE 2009) | imbalanced-learning reference | ⚪ |
| Settles (2009) | active learning survey | ⚪ |

---

## What this matrix establishes for us

- The **random + LR proxy** baseline (Chung) and the **cluster-bandit + retrain**
  sampler (LTS) are both real, published, and numerically characterised. Our
  comparisons must reproduce/reimplement these faithfully and say which.
- The precise gap — **LTS-style positive discovery at proxy-training speed, with
  query-guided initialization** — is not demonstrated by any single paper here.
  Whether that gap is *novel* vs. SEALS/AnchorAL (which already do
  neighbourhood/anchor retrieval) is examined in `RESEARCH_GAPS.md`.


---

## Step 2 corrections

- **Chung semantic-ranking benchmark (clarification).** The IR-benchmark numbers
  I verified (FIQA 0.0703 / SciFact 0.508 / SCIDOCS 0.107 / TREC-COVID 0.551 for
  LLM; Re-Ranker/Proxy columns) are **nDCG@10 for the semantic *ranking*
  (AI.RANK) operator**, where the proxy is trained on 200 random samples from a
  500-candidate per-query set. They are **not** AI.IF (semantic filter) F1
  numbers and must not be quoted as such. The needle-in-haystack "near
  impossible" statement pertains to establishing a balanced *training* sample at
  extreme selectivity. (Corrects any earlier doc that conflated Chung's ranking
  benchmark with filter F1.)
- **BGE pooling (confirmed).** BGE-small-en-v1.5 sentence embedding = **CLS
  token (first position)** pooling, L2-normalized. Our embedder implements CLS
  pooling; pinned revision `5c38ec7c…`. (Corrects any earlier description that
  implied mean pooling.)
- **PROBE / OASIS / AutoTAR / nonmyopic active search** (added Step 1.5) remain
  the basis for stating the hybrid is **not novel**; S2 (greedy relevance
  feedback) is explicitly a reimplementation of AutoTAR/CAL.

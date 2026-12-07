Sources: [[LTS_Wildlife_Trafficking_Barbosa]] (Barbosa et al., SIGMOD '25), Chung et al. arXiv 2603.15970 (SIGMOD '26), comparison in [[LTS_vs_Chung_Proxy_Comparison]]
Code: `pipeline/p6/` (harness + all steps), `pipeline/tests/` (synthetic smoke test + fault injection). Status: **decisions fixed 2026-11-19** (rev. 3). Rev. 2 added plain-language overviews + jargon notes

# Project 6 pipeline: proxy models for needle-in-a-haystack semantic filters

> [!abstract] The whole project in plain words
> We have big tables of text: Wikipedia comments, news-site comments, legal contracts, scientific abstracts. We ask one yes/no question about every row, for example *"is this comment a threat?"* or *"does this contract chunk contain a non-compete clause?"*. A large language model (LLM) answers these questions well, but each answer costs money and time. At 1.8 million rows, asking the LLM about every row is too expensive.
>
> The trick both papers use: **pay the LLM to answer for only a small number of rows** (a few hundred to 2,000), **train a tiny, cheap classifier on those answers**, and let the tiny classifier answer for all the other rows. The tiny classifier is the **proxy**. It costs essentially nothing per row.
>
> This works when "yes" rows are common. It breaks when they are rare. If only 0.3% of comments are threats, a random set of 500 rows has about 1–2 threats in it, and the proxy has nothing to learn "threat" from. That is exactly where Chung et al. report failure and fall back to asking the LLM about everything.
>
> **Our question: does choosing *which* rows to send to the LLM, more cleverly than at random, fix the rare-"yes" case?** We compare three ways of choosing:
> 1. **Random**, the baseline. It is also what Chung's system does by default for filters.
> 2. **Chung-style active learning.** Ask the current proxy which rows look like "yes", and make sure part of every batch comes from those.
> 3. **LTS**, our main contender. Group the table into topic clusters once. A small "bandit" algorithm then learns which clusters are worth spending labels on, and inside a chosen cluster we take the rows the proxy thinks are "yes" first.
>
> ==Everything else is frozen== and identical across the three: the same text representation (embeddings), the same proxy model, the same LLM, the same number of LLM calls, the same starting rows, and the same test. So **any difference in cost vs. F1 comes from the chooser (the sampler) alone.**
>
> What we measure: for 250 / 500 / 1,000 / 2,000 LLM labels, how good is each proxy against the true answers (F1), does it get within 0.1 F1 of the LLM itself (Chung's accept/fall-back rule), how many real "yes" rows each chooser managed to find, and how much compute time the choosing itself takes.

> [!note]- Cast of characters (terms used everywhere below)
> - **Predicate**: the yes/no question, written in plain English. In Chung's SQL it is the text inside `AI.IF("...", column)`.
> - **Positive / negative**: a row where the predicate is true / false. A **needle** is a positive in a predicate where positives are very rare (≤ 5%, often < 1%).
> - **Prevalence (π)**: the fraction of rows that are positive. Jigsaw threat: π = 0.30%.
> - **Teacher**: the LLM (Gemini Flash) that labels the rows we pay for. Its answers are **teacher labels** (also called pseudo-labels). They can be wrong.
> - **Gold labels**: the true answers that ship with the benchmark datasets (human annotations). In a real deployment nobody would have these. We use them only to *grade*, never to *choose* rows (see the firewall below).
> - **Student / proxy**: the cheap classifier trained on teacher labels. Here it is logistic regression on embeddings.
> - **Arm**: one of the three samplers (random, strat_al, lts). Not to be confused with a bandit *arm* inside LTS, which is a cluster.
> - **Budget (B)**: how many teacher labels an arm is allowed to request.
> - **Pool**: the rows an arm is allowed to choose from (the haystack).
> - **Seed**: the random-number starting point. Running with 5 different seeds tells us how much the results wobble by chance.

**Research question.** At a fixed LLM-label budget, does *where you spend the labels* decide whether a cheap proxy can replace the LLM for a rare-positive semantic filter? Three samplers, everything else frozen:

| Arm | What it is | From |
|---|---|---|
| `random` | uniform sample, one-shot | ==Chung's default sampler for AI.IF==, so this arm *is* Chung's filter pipeline |
| `strat_al` | score the whole pool with the current proxy, always draw half of each batch from the predicted-positive stratum | Chung's "AL (Stratified)" (used there mainly for AI.RANK) |
| `lts` | clusters as bandit arms, Thompson sampling, positives prioritised inside the pulled cluster, reward = validation improvement | LTS Algorithm 1 + sample selection |

Fixed across arms: bge-small-en-v1.5 embeddings (pre-computed, Chung's "pre-computed" regime), **LR with `class_weight="balanced"`** (Chung's student), same teacher (Gemini Flash) behind one shared label cache, same budget, same seed batch per seed, same eval.

> [!important] The one-line thesis
> Chung's proxy fails exactly where positives are rare (SciFact nDCG@10 0.0098 vs LLM 0.508) and falls back to the LLM. LTS was built for rare positives but never tested with a frozen-embedding LR student or on public benchmarks. ==We run Chung's student + gate with LTS's sampler on the data where Chung gives up.==

---

## 0. Diagram

> [!abstract] In plain words
> The pipeline is a chain of steps. After each step an automatic **inspection** (a checkpoint, C1–C7) runs a list of checks. A red check (FAIL) stops the pipeline, because something is wrong and later numbers would be meaningless. A yellow check (WARN) lets it continue but writes the problem down. Some values, such as which rows went into the test set, are **frozen**: they are written down the first time, and every later run must reproduce them exactly. If anything drifts, it is caught instead of silently changing the results.

> [!info]- Jargon: checkpoint, FAIL vs WARN, manifest, freeze, hash
> - **Checkpoint / harness**: the checking code (`p6/harness.py`, `p6/checks.py`) wrapped around each step. "Harness" because it straps around the experiment the way a test harness straps around software.
> - **FAIL vs WARN**: FAIL = invariant broken (leakage, misaligned files, overspent budget). These must never happen, so the step aborts. WARN = something worth knowing that may be a genuine finding (e.g. "positives aren't concentrated in any cluster"). It is logged, not fatal. All checks in a step run before the abort, so one run lists every problem.
> - **`checks.jsonl`**: an append-only log, one line per check: name, pass/fail, observed value, expected value.
> - **Manifest / `freeze`**: `manifest.json` stores values that must stay fixed across reruns (config hash, split hashes, cluster hash, prompt hash, prevalence). The first run writes them, later runs assert equality.
> - **Hash**: a short fingerprint (SHA-256, truncated to 16 hex characters) of, e.g., the sorted list of test row ids. Changing even one id changes the hash completely, so comparing two 16-character strings is enough to prove two splits are identical.

```mermaid
flowchart TD
    subgraph S1["Step 1 · Embeddings (done)"]
        E[".npy + parquet per dataset<br/>bge-small fp16, normalised"]
    end
    E --> C1{{"C1 embedding checks<br/>shape · norms · alignment · fingerprint"}}
    C1 --> P["Step 2 · Predicates + gold<br/>Bundle(ids, X, gold, groups, text)"]
    P --> C2{{"C2 predicate checks<br/>prevalence · learnability AUC · lexical shortcut · SciFact recall@K"}}
    C2 --> SP["Step 3 · Frozen splits<br/>test 20% · dev (enriched gold) · pool · test_llm · pilot"]
    SP --> C3{{"C3 split checks<br/>partition · group leakage · prevalence · dup leakage · frozen hashes"}}
    C3 --> CL["Step 4 · Cluster pool once<br/>k-means K=10 (LTS)"]
    C3 --> T["Step 5 · Teacher<br/>Gemini Flash · T=0 · JSON · thinking off · cache"]
    CL --> C4{{"C4 cluster checks<br/>min size ≥ batch · gold lift diagnostic"}}
    T --> C5{{"C5 teacher pilot<br/>κ · TPR · precision @ prevalence · determinism · cost projection"}}
    C4 --> L
    C5 --> L["Step 6 · Shared loop × 3 arms × 5 seeds<br/>seed batch 100 → rounds of 50 → snapshots at 250/500/1k/2k"]
    L --> C6{{"C6 loop guard (per round, aborts)<br/>pool-only · no relabel · budget · same seed batch · rerun identical"}}
    C6 --> EV["Step 7 · Evaluate<br/>LTS view: F1/P/R/AP vs gold on test<br/>Chung view: F1_proxy vs F1_LLM, rel. acc, gate t=0.1"]
    EV --> C7{{"C7 eval checks<br/>no test labelled · ceiling tripwire · anchor reproduces Chung · ledger"}}
    C7 --> R["Step 8 · Report<br/>F1-vs-labels curves · positives found per call · gate flips · cost & sampling time"]
```

Every `C*` is a `with h.step("C3 splits"):` block in `p6/harness.py`. A **FAIL** check aborts the step after all its checks have run (so one run shows every problem); a **WARN** is logged and printed. `h.freeze(key, value)` writes split/cluster/prompt hashes and prevalences to `manifest.json` on the first run and asserts equality on every rerun. Log: `checks.jsonl` per predicate.

### Gold-label firewall

> [!abstract] In plain words
> Our datasets come with the true answers. A real user of a proxy system would *not* have them, so if any sampler peeked at them while choosing rows, the comparison would be fake. The code makes peeking impossible: the samplers are handed an object that simply has no field for the true answers. The table below lists every place the true answers *are* used and why each one is safe. The one place that counts as an extra cost is LTS's validation set, because LTS's own design requires about 500 expert-labelled rows to compute its reward.

> [!info]- Jargon: PoolView, enriched dev set
> - **`PoolView`**: the only object a sampler receives. It holds the pool embeddings, row ids, the teacher labels collected so far (−1 = not yet labelled), and the current proxy model. It is declared with Python `__slots__` and no gold slot, so `ctx.gold` raises an error. C6 asserts this at startup.
> - **Enriched**: deliberately over-represents positives (here up to 150 positives + 850 negatives, i.e. 15% positives even when the population has 0.3%). This is needed to measure anything about the rare class with a small labelled set. Step 3 explains how metrics are corrected back to the true prevalence.
Pool gold never reaches a sampler: samplers get a `PoolView` (X, ids, teacher labels, current model) that has no gold field, and C6 asserts it.

| Where gold is used | Why | Counts as cost? |
|---|---|---|
| C2 learnability / lexical diagnostics | Is the predicate learnable at all | no (offline diagnostic) |
| C4 cluster lift | Does LTS have anything to exploit | no (report only, never an input) |
| `dev` (~150 pos / 850 neg) | LTS reward validation (LTS used ~500 expert labels) + teacher pilot | **yes, LTS only**: report as "LTS also consumed 1,000 gold labels" |
| `test`, `test_llm` | Final evaluation | no |

---

## Step 1 · Embeddings (done) → C1

> [!abstract] In plain words
> Every text was turned into a list of 384 numbers, its **embedding**, by the bge-small model. Texts with similar meaning land close together in that 384-dimensional space, which is what lets a simple classifier and a simple clustering work at all. This step is already done. The checkpoint makes sure the saved files are what we think they are: right shape, no broken numbers, every vector of length 1, and above all that **row i of the number file really belongs to row i of the text table**. If those two got shuffled, every later label would be attached to the wrong text, and nothing else would notice.

> [!info]- Jargon: embedding, L2 normalisation, cosine similarity, fp16, collapse, spot check, query instruction
> - **Embedding**: a fixed-length vector (here 384 floats) a neural encoder produces for a text. Trained so that cosine similarity tracks semantic similarity.
> - **L2-normalised / unit norm**: each vector is rescaled so its Euclidean length ‖x‖ = √(Σxᵢ²) = 1. Then the **cosine similarity** cos(x, y) = x·y / (‖x‖‖y‖) is just the dot product x·y, which ranges from −1 to 1. LR and k-means both behave better and more interpretably on the unit sphere. We allow |‖x‖ − 1| ≤ 0.01 because of storage precision:
> - **fp16** (half precision, 16-bit floats) has about 3 significant decimal digits, so a stored unit vector comes back with norm 1 ± ~0.001. We load into float32 for computation.
> - **Collapse / anisotropy**: a broken encoder or pooling bug can map everything to nearly the same vector (mean pairwise cosine ≈ 1). Healthy sentence embeddings have a positive but clearly < 1 average cosine between random pairs, with real spread. The check requires mean in (0, 0.95) and std > 0.02.
> - **Re-encode spot check**: take 32 random rows, run their text through the model again, and compare to the stored vectors. cos ≥ 0.99 for all 32 proves both "same model, same settings" and "rows aligned". A shuffled file would give cos ≈ 0.3–0.6 on most rows.
> - **Fingerprint**: shape + hash of the first 1,000 vectors, frozen, so a silent re-embedding is caught.
> - **Query instruction (bge)**: bge v1.5 was trained for retrieval with an optional prefix on the *query* side ("Represent this sentence for searching relevant passages: "). Documents get no prefix. Matters only for SciFact claims, which play the query role.

**In:** the existing Drive files. **Out:** `(df, X float32)` per dataset via `data.load_embeddings`.

Already decided and done: bge-small-en-v1.5, FlagModel fp16 on T4, `normalize_embeddings=True`, single encode pass. SciFact corpus = title + abstract. CUAD = 18,530 chunks / 408 contracts (1500 chars, step 1200, offsets saved).

> [!warning] SciFact claims
> bge v1.5 retrieval works best when **queries** carry the instruction `"Represent this sentence for searching relevant passages: "` (FlagModel `encode_queries` adds it when `query_instruction_for_retrieval` is set). If the claims were encoded with plain `encode`, C2's recall@K check decides whether to re-encode the claims (cheap: 1,109 claims).

**C1 checks** (`checks.check_embeddings`)

| Check | Threshold | Severity | Why |
|---|---|---|---|
| rows(npy) == rows(parquet) | equal | FAIL | misalignment silently scrambles labels |
| dim | 384 | FAIL | wrong model |
| finite | all | FAIL | fp16 overflow |
| max \|‖x‖−1\| | ≤ 1e-2 | FAIL | fp16 storage gives ~1e-3; LR/k-means assume unit sphere |
| zero vectors | 0 | FAIL | empty texts |
| ids unique | yes | FAIL | CUAD ids / Civil row ids |
| random-pair cos | mean ∈ (0, 0.95), std > 0.02 | FAIL | collapse / wrong pooling |
| duplicate texts | ≤ 5% | WARN | Civil Comments has many |
| re-encode 32 random rows, cos to stored | ≥ 0.99 | FAIL (WARN if no encoder passed) | ==the only check that proves row i of the npy is row i of the parquet== |
| fingerprint (shape + sha of first 1k rows) | frozen | FAIL on drift | someone re-embedded |

```python
# Colab, once per dataset
from FlagEmbedding import FlagModel
from p6.harness import Harness
from p6.checks import check_embeddings
from p6.data import load_embeddings

enc = FlagModel("BAAI/bge-small-en-v1.5", use_fp16=True, devices="cuda:0")
encoder = lambda texts: enc.encode(texts, batch_size=64, normalize_embeddings=True)

h = Harness("/content/drive/MyDrive/p6/runs/_embeddings")
df, X = load_embeddings(".../jigsaw_train.npy", ".../jigsaw_train.parquet", id_col="id")
with h.step("C1 jigsaw"):
    check_embeddings(h, "jigsaw", df, X, "id", text_col="comment_text", encoder=encoder)
```
For SciFact pass the same text that was embedded (title + abstract joined exactly as during encoding), otherwise the spot check fails for the wrong reason.

---

## Step 2 · Predicates + gold labels → C2

> [!abstract] In plain words
> Here each dataset becomes one or more concrete yes/no questions with known true answers. We pick two kinds. **Anchors** have common-ish positives (~8–10% toxic comments) and should reproduce Chung's published result. If they don't, the pipeline is probably buggy. **Needles** have rare positives (0.3% threats, a rare legal clause, evidence abstracts for a claim), and that is where the question is actually tested.
>
> Before spending anything we ask three cheap questions using the true answers offline:
> 1. Is the positive rate what the dataset documentation says? If not, we have the wrong column or threshold.
> 2. Could a classifier on these embeddings separate yes from no *even with perfect labels*? If not, no sampler can win and the predicate is pointless.
> 3. Is the question secretly solvable by one keyword? If so, it isn't a semantic filter.
>
> SciFact needs reshaping. Its natural form is "find the 1–2 abstracts that support this claim" (a ranking task). We turn it into a filter over (claim, abstract) pairs.

> [!info]- Jargon: prevalence, anchor vs needle, Bundle, soft labels, ROC-AUC, learnability check, lexical shortcut
> - **Prevalence π** = positives / rows. Determines how hard random sampling is: the expected number of positives in a random sample of n rows is n·π (500 × 0.003 = 1.5).
> - **Anchor vs needle**: an anchor predicate is chosen to match a setting where Chung's proxy *works* (Toxic Conversations, ~8% positive, proxy 0.653 vs LLM 0.648 macro-F1). It is a sanity reference. Needles are the regime under study.
> - **Bundle**: the uniform data object every later step consumes: aligned arrays `ids, X, gold, groups, text` (+ `soft`). Building one per predicate means steps 3–7 are dataset-agnostic.
> - **Soft labels (Civil Comments)**: each comment was rated by several annotators, and `toxicity` = fraction who said toxic (0–1). We binarise at ≥ 0.5 (majority), the convention of the Jigsaw Unintended Bias competition. Rows near 0.5 are genuinely ambiguous, so C5 reports how the teacher behaves per soft-label bin.
> - **ROC-AUC**: the probability that a randomly chosen positive gets a higher score than a randomly chosen negative. 0.5 = coin flip, 1.0 = perfect ranking. It ignores prevalence, so it is good for asking "is there signal at all?", but it is too optimistic for rare classes (see AP in step 7).
> - **Learnability check (gold-CV)**: train the *same* LR student on gold labels with 5-fold cross-validation (train on 4/5, score the held-out 1/5, rotate) over ≤ 20k rows. If ROC-AUC < 0.70 even with perfect labels, the embedding doesn't encode the concept and the predicate is dropped. It is a ceiling check, never an input to any arm.
> - **Lexical shortcut**: for every word/bigram, compute the F1 of the rule "positive iff the text contains this token". If one token already hits F1 ≥ 0.8 (e.g. "governing law" for CUAD's Governing Law clause), the filter is a grep, and neither LLMs nor samplers matter.
> - **Grouped data**: rows that belong together (chunks of one contract, candidate abstracts of one claim). They must never be split across train and test, otherwise the model sees near-copies of test rows during training.

> [!info]- Jargon: SciFact pair formulation, Top-K pre-filter, recall@K, Hadamard product
> - **Pair rows**: a row = (claim, abstract). Positive iff the abstract is listed as SUPPORT/CONTRADICT evidence for the claim. `cited_doc_ids` are *not* positives, because they include abstracts cited but judged "not enough info".
> - **Top-K pre-filter**: the full cross product (809 claims × 5,183 abstracts ≈ 4.2M pairs) has π ≈ 0.02%. We keep, per claim, the K = 100 abstracts with highest cosine to the claim. This is the same Top-K similarity pre-filter Chung uses for AI.RANK, applied once to *define* the table, identical for every arm. Result: ~80.9k pairs, π ≈ 1%.
> - **Recall@K**: the share of all gold evidence pairs that survive the top-K cut. It caps achievable recall: if recall@100 = 0.9, no proxy can find the missing 10%. Required ≥ 0.85 (FAIL) / ≥ 0.95 (WARN).
> - **Hadamard product c ⊙ a**: element-wise product of the claim and abstract vectors (cᵢ·aᵢ for i = 1..384). Its sum is exactly the cosine c·a, so an LR with equal weights on all 384 features *is* cosine ranking. LR can then learn to weight dimensions differently, so it starts at the retrieval baseline and can only improve on it. We multiply by d = 384 so each feature is O(1) instead of O(1/d), which keeps LR's default regularisation sensible, and we append the raw cosine as a 385th feature.

**In:** `(df, X)`. **Out:** a `Bundle(name, ids, X, gold, groups, text[, soft])` per predicate.

| Predicate | Builder | Rows | Gold prevalence | Role | Why |
|---|---|---|---|---|---|
| `jigsaw/toxic` | `build_jigsaw(df, X, "toxic")` | 159,571 | 9.58% (15,294) | anchor | moderate-rare, sanity anchor |
| `jigsaw/threat` | `build_jigsaw(df, X, "threat")` | 159,571 | ==0.30%== (478) | needle | same corpus, 30× rarer: isolates rarity |
| `civil/toxicity` | `build_civil(df, X, "toxicity")` (≥ 0.5) | 1,804,874 | ~8% (freeze on first run) | anchor | **closest to Chung's Toxic Conversations** (MTEB's set is sampled from the Civil Comments / Jigsaw Unintended Bias data); LTS's 700k scale axis |
| `cuad/<clause>` | `build_cuad(...)` | 18,530 | 1–5% target | needle, grouped | nuanced legal predicate, teacher noise expected (LTS sharks, Chung Emotion/FEVER) |
| `scifact/evidence` | `build_scifact_pairs(..., k=100)` | ~80.9k pairs (809 claims × 100) | ~1% | needle, grouped | ==Chung's documented failure==, reformulated as a filter |

**SciFact as a filter.** A row is a `(claim, abstract)` pair; predicate = "the abstract contains evidence that supports or refutes the claim" (positives = `evidence` keys, *not* `cited_doc_ids`). The table is the top-K=100 cosine candidates per claim (Chung's own Top-K pre-filter, applied once to define the table, identical for all arms). Features `[d·(c⊙a), cos(c,a)]`: an LR with uniform weights on `c⊙a` reproduces cosine ranking, so the student starts at the retrieval baseline and can only add to it. Train claims → dev/pool, `claims_dev` → test (`fixed_test_mask`), grouped by claim. ==Report it as filter F1, not nDCG@10, and say the setting differs from Chung's Table 8.==

**CUAD clause choice** is data-driven, run once:
```python
from p6.data import cuad_spans, cuad_clause_table
spans = cuad_spans(qa_train)                      # strips the separate_questions _N suffix
assert spans.clause.nunique() == 41, spans.clause.nunique()
tab = cuad_clause_table(chunks, spans)            # chunk_rate, pos_chunks, contracts_with
cands = tab[(tab.chunk_rate.between(0.01, 0.05)) & (tab.contracts_with >= 60)]
```
Then run C2 on each candidate and keep the one(s) with **no lexical shortcut** (best single-token F1 < 0.8 rules out e.g. "Governing Law") and gold-CV AUC ≥ 0.8. Teacher κ on the pilot (C5) is the final filter. Candidates I'd expect to survive: Non-Compete, Uncapped Liability, Most Favored Nation, Change of Control, Covenant Not To Sue (not verified, the table decides).

**C2 checks** (`checks.check_predicate`)

| Check | Threshold | Severity | Why |
|---|---|---|---|
| gold binary, arrays aligned | — | FAIL | |
| prevalence in spec range | per predicate, `config.PREDICATES` | FAIL | wrong column / wrong threshold |
| positives | ≥ 100 | FAIL | test F1 needs ≥ ~20 test positives |
| prevalence | frozen | FAIL on drift | |
| needle regime | ≤ 5% | WARN | |
| gold-CV ROC-AUC (5-fold LR, ≤ 20k rows, all positives kept up to 5k) | ≥ 0.70 FAIL, ≥ 0.80 WARN | | if LR on bge can't separate *gold*, no sampler can win: predicate is out |
| best single token/bigram F1 | < 0.8 | WARN | otherwise the filter is a grep and the study says nothing |
| one group holds > 10% of positives | — | WARN | CUAD: one contract dominates the clause |
| SciFact recall@K of gold evidence | ≥ 0.85 FAIL, ≥ 0.95 WARN | | pre-filter caps achievable recall; if low, re-encode claims with the query instruction or raise K |

---

## Step 3 · Frozen splits → C3

> [!abstract] In plain words
> Before any experiment we divide the rows into piles with strict rules about who may look at what. Then we lock the piles.
> - **test** (20%): the final exam, used only for grading at the end.
> - **dev**: a small set of true answers that LTS needs for its reward, also reused to test the LLM before trusting it.
> - **pool**: everything else, the haystack the samplers choose from. They only ever see LLM answers for it.
> - **test_llm** and **pilot**: small samples inside test and dev, deliberately packed with extra positives, so that rare-class numbers are measurable without labelling thousands of rows.
>
> Because those small samples have far more positives than reality, every number computed on them is re-weighted back to the real positive rate. The checkpoint proves the piles don't overlap, that no contract or claim straddles two piles, that test has the same positive rate as the whole dataset, and that the piles are byte-for-byte identical on every rerun.

> [!info]- Jargon: stratified split, StratifiedGroupKFold, leakage, enriched sample, importance weights (worked example)
> - **Stratified split**: a random split that keeps the positive rate the same in each part. With 478 threats, an unstratified 20% test could by chance get 70 or 120 positives. Stratified gives ~96.
> - **StratifiedGroupKFold**: scikit-learn splitter that assigns whole *groups* (contracts, claims) to folds while keeping each fold's positive rate close to the overall rate. We take one of 5 folds as test → ~20%.
> - **Leakage**: any path by which information about test rows reaches training or selection. Examples: the same contract in train and test, an exact duplicate comment in both, or a sampler reading gold. Leakage inflates scores and is the most common reason ML results don't replicate.
> - **Enriched sample**: drawn with a fixed number of positives and negatives (e.g. 300 + 1,700) instead of at the natural rate. It gives tight estimates for the rare class with few rows.
> - **Importance weights** restore the population. If the sample's positive share is p_s and the population's is π, then positives get weight π / p_s and negatives (1 − π) / (1 − p_s). Example for Jigsaw threat: test_llm = 300 pos + 1,700 neg → p_s = 0.15, π = 0.003. Positive weight = 0.003 / 0.15 = 0.02, negative weight = 0.997 / 0.85 ≈ 1.173. So weighted, the sample "contains" 6 positives and 1,994 negatives, the real ratio, while every positive still contributes information. Weighted precision/F1/AP are then unbiased estimates of their population values.
> - **Dropped rows**: dev is built from whole groups, and surplus negatives in those groups are trimmed to keep dev small. The trimmed rows are not put back in the pool, because their group is "dev" and must not straddle piles. They are simply unused.
> - **Exact / near duplicates**: the same (or almost the same, cosine ≥ 0.98) text in both pool and test. It is common in comment data (copy-pasted spam). More than 2% exact overlap fails, because the proxy would be graded partly on rows it effectively trained on.

**In:** Bundle. **Out:** `splits.npz` + hashes in `manifest.json` (`splits.make_splits`).

| Split | Size | Gold used for | Construction |
|---|---|---|---|
| `test` | 20% | final eval only | stratified; `StratifiedGroupKFold` by contract (CUAD) / claim; SciFact = `claims_dev` |
| `dev` | ≤150 pos + ≤850 neg (pos capped at 25% of remaining pos) | LTS reward + teacher pilot | whole groups, positive-enriched, removed from pool |
| `pool` | the rest | **never** | the haystack |
| `test_llm` | ≤300 pos + ≤1,700 neg ⊂ test | teacher labels once → F1_LLM, gate | enriched, importance-weighted back to population prevalence |
| `pilot` | ≤100 pos + ≤400 neg ⊂ dev | C5 | enriched |

Why enriched + weights: at 0.30% prevalence a random 2,000-row test_llm has ~6 positives. Every metric on an enriched set uses `enrich_weights(y, π)` so it estimates the population value (weighted F1/AP).

**C3 checks** (`checks.check_splits`)

| Check | Threshold | Severity |
|---|---|---|
| test/dev/pool/dropped partition all rows | exact | FAIL |
| pilot ⊂ dev, test_llm ⊂ test | exact | FAIL |
| group disjointness test↔pool, test↔dev, dev↔pool | 0 shared groups | FAIL |
| test prevalence vs population | within max(20% rel., 3 SE) | FAIL |
| test fraction | 0.20 ± 0.05 (not SciFact) | FAIL |
| dev positives | ≥ 30 FAIL, ≥ 100 WARN | |
| pool positives | ≥ 30 | FAIL |
| exact test texts also in pool | ≤ 2% FAIL, ≤ 0.5% WARN | (dedupe test against pool if Civil trips it) |
| near-dup test rows (cos ≥ 0.98 to pool, 1k sample) | ≤ 2% | WARN |
| split id-hashes | frozen | FAIL on drift |

---

## Step 4 · Cluster the pool once → C4

> [!abstract] In plain words
> LTS's idea is that positives are not spread evenly. Threats cluster in certain kinds of heated conversation, non-compete clauses in certain kinds of employment contract. So we sort the pool into 10 topic piles, once, by embedding similarity. During the experiment, LTS's bandit picks a pile each round. The checkpoint makes sure every pile is big enough to supply a full batch, and, using the true answers *for diagnosis only*, measures whether positives really are concentrated in some piles. If they aren't, LTS has no advantage to exploit and we can predict "LTS ≈ AL" before spending a cent.

> [!info]- Jargon: k-means, spherical k-means, MiniBatchKMeans, HDBSCAN/BERTopic, lift
> - **k-means**: picks K centre points and assigns each row to its nearest centre, then moves each centre to the mean of its rows, and repeats until stable. `n_init=3` runs it from 3 random starts and keeps the best.
> - **Spherical k-means**: k-means for direction rather than position. For unit vectors, ‖x − y‖² = 2 − 2·cos(x, y), so "nearest by Euclidean distance" equals "most similar by cosine". Plain k-means on normalised embeddings is therefore spherical k-means up to the centres not being re-normalised, which barely matters in practice.
> - **MiniBatchKMeans**: the same algorithm updated on random mini-batches of 8,192 rows. Used above 200k rows (Civil Comments 1.4M pool) because full k-means would be slow. Results are slightly noisier but the seed is fixed.
> - **HDBSCAN / BERTopic**: what LTS used. BERTopic = embed → UMAP down to ~5 dimensions → HDBSCAN density clustering. HDBSCAN marks low-density rows as noise (cluster −1), often 20–50% of the data. As a bandit arm, that would be either one giant "random" arm or unusable, which is why we use k-means and keep BERTopic as an optional ablation.
> - **Merging small clusters**: any cluster with fewer rows than one batch (50) is dissolved into the nearest remaining centre, so every pull can return a full batch.
> - **Lift**: (positive rate inside a cluster) / (positive rate in the whole pool). Lift 5 = that cluster is 5× richer in positives than average. Max lift ≥ 2 is our "something to exploit" bar. It is computed with gold, written to the report, and never given to a sampler.

**In:** pool embeddings. **Out:** `clusters.npy`.

- k-means on normalised bge (= spherical k-means), **K = 10** (decided; K = 20 is an ablation), MiniBatch above 200k rows, seed fixed, ==one clustering per predicate shared by all seeds== (LTS clusters once; seed variance then comes from sampling only).
- Not BERTopic/HDBSCAN: HDBSCAN's noise cluster would be one huge or un-pullable arm. BERTopic-style (UMAP 5-d + HDBSCAN) can be an ablation.
- Clusters smaller than one batch are merged into the nearest centroid so every pull can return a full batch.
- **K vs rounds**: 1,900 adaptive labels / 50 per round = 38 pulls. With K=10 that's ~3.8 pulls per arm (K=20 would give ~1.9). LTS ran 10 iterations; with many more arms than pulls Thompson sampling degenerates into uniform exploration. C0 warns if rounds < 1.5·K.

**C4 checks** (`checks.check_clusters`)

| Check | Threshold | Severity | Why |
|---|---|---|---|
| K' ≥ 2 after merging | | FAIL | |
| min cluster size | ≥ batch (50) | FAIL | a pull must fill a batch |
| largest cluster share | ≤ 35% | WARN | one arm = random sampling |
| cluster hash | frozen | FAIL on drift | |
| **gold lift** = max cluster prevalence / pool prevalence | ≥ 2 | WARN | ==if positives aren't concentrated in some cluster, LTS has nothing to exploit: predict LTS ≈ AL before running== |
| share of positives in top-20% clusters | report | INFO | |

---

## Step 5 · Teacher → C5

> [!abstract] In plain words
> The teacher is the LLM that answers yes/no for the rows we pay for. We make it as repeatable as possible: no randomness, forced to answer in a fixed JSON format, no hidden "thinking" tokens. Every answer is stored in a local database, so the same row is never paid for twice and always gets the same answer, whichever sampler picked it. Before trusting the teacher with the real budget we give it a **pilot exam**: 500 rows (100 yes, 400 no) where we know the true answer, and check how often it agrees.
>
> The subtle part: on a rare predicate, the teacher's *false alarms* matter far more than its misses. With 0.3% real threats, a teacher that wrongly says "threat" for just 3% of harmless comments produces about 10 false threats for every real one the samplers find. So the check measures precision **at the real positive rate**, not on the balanced pilot.

> [!info]- Jargon: temperature 0, structured output, thinking budget, prompt hash, label cache, requests vs billed, zero-/few-shot
> - **Temperature 0**: sampling temperature controls randomness in the LLM's next-token choice. At 0 the model takes the most likely token, so the same prompt gives (nearly always) the same answer. Determinism is re-tested in C5.
> - **Structured output / JSON schema**: the API is told the reply must be `{"label": "yes"}` or `{"label": "no"}`. That removes free-text parsing errors and keeps output to a handful of tokens.
> - **Thinking budget = 0**: Gemini 2.5 Flash can spend hidden "reasoning" tokens before answering. They are billed as output tokens and add latency. For a single yes/no label we turn them off. (Newer Gemini versions may name this setting differently, which is why the model id is pinned.)
> - **Prompt hash**: hash of model id + template + predicate text + few-shot examples. Part of the cache key, frozen in the manifest. Editing the prompt after the pilot creates new cache entries and trips the frozen-hash check, which is how we prevent quietly tuning the prompt mid-study.
> - **Label cache**: a SQLite table keyed by (predicate, row id, model, prompt hash). It stores the label, the raw reply, token counts, and latency. Two consequences: (1) arms are compared on *identical* labels for shared rows, so teacher noise isn't a difference between arms; (2) the cost ledger comes for free.
> - **Requests vs billed**: *requests* = labels an arm asked for (the x-axis, as if the arm ran alone). *Billed* = cache misses = what we actually pay. Billed < requests because the seed batch is shared and arms overlap.
> - **Zero-shot vs few-shot**: zero-shot = only the predicate description. Few-shot = plus a few labelled examples in the prompt (LTS used few-shot with written rationales). We start zero-shot (Chung's setting) and add 4 shots only if the pilot fails.

> [!info]- Jargon: Cohen's κ, TPR/FPR, precision at prevalence (worked example), rule of three
> - **Cohen's κ (kappa)**: agreement between two labelers corrected for chance. κ = (p_o − p_e) / (1 − p_e), where p_o = observed agreement and p_e = agreement expected if both labeled at random with their own yes-rates. 0 = chance, 1 = perfect, ≥ 0.6 is usually called "substantial". On a 100/400 pilot a labeler that always says "no" gets 80% raw agreement but κ = 0, which is why we use κ and not accuracy.
> - **TPR (recall, sensitivity)** = share of true positives the teacher says yes to. **FPR** = share of true negatives it wrongly says yes to.
> - **Precision at population prevalence**: what fraction of the teacher's "yes" answers are truly positive *in the real pool*:
>   $$\text{prec}(\pi) = \frac{TPR\cdot\pi}{TPR\cdot\pi + FPR\cdot(1-\pi)}$$
>   Example: TPR = 0.9, FPR = 0.03, π = 0.003 → 0.0027 / (0.0027 + 0.0299) ≈ **0.083**. On the balanced pilot (π = 0.2) the same teacher shows precision 0.18 / (0.18 + 0.024) ≈ 0.88, which looks great. This is the single most important number for needle predicates, and the fault-injection test checks that it is caught.
> - **Rule of three**: if 0 false positives are seen among n negatives, the 95% upper confidence bound on FPR is ≈ 3/n (3/400 = 0.75%). We recompute precision with that upper bound and WARN if it falls below 0.5, because 400 clean negatives can't rule out an FPR that would still hurt at 0.3% prevalence.

**In:** predicate description, pilot rows. **Out:** `labels.sqlite` (cache + ledger), frozen prompt hash.

- **Gemini Flash**, pin one model id for the whole study (default `gemini-2.5-flash`, which is what Chung used), `temperature=0`, JSON schema `{"label": "yes"|"no"}`, `thinking_budget=0`, `max_output_tokens=16`. Reasons: deterministic, ~1 content token out, no reasoning tokens billed, no free-text parsing.
- Prompt = Chung-style predicate text (`config.PREDICATES[...].description`), zero-shot. LTS used few-shot with rationales; add 4 shots only if the pilot fails, and freeze after at most 3 prompt iterations (prompt-dev calls are logged as their own cost line).
- **Cache key = (predicate, row_id, model, prompt_hash).** A row picked by two arms or two seeds is billed once and gets the *same* label in both, so label noise isn't a confound between arms. Per-arm accounting counts *requests* (the budget axis); the ledger also reports *billed* calls (what we actually pay).
- Unparseable after 5 retries → label −1, treated as 0, rate checked.

**C5 checks** (`checks.check_teacher_pilot`), pilot = 100 pos + 400 neg from dev

| Check | Threshold | Severity | Why |
|---|---|---|---|
| parse failures | ≤ 1% | FAIL | |
| Cohen κ vs gold | ≥ 0.5 FAIL, ≥ 0.7 WARN | | LTS Table 6: weak labeler → weak student (GPT-4o-mini 0.59 vs GPT-4 0.816) |
| TPR | ≥ 0.7 | FAIL | |
| **precision at population prevalence** = TPR·π / (TPR·π + FPR·(1−π)) | ≥ 0.5 (point), WARN on rule-of-three FPR upper bound | FAIL | ==at π = 0.3%, a 3% FPR looks great on a balanced pilot but gives precision ≈ 0.09: most "positives" the arms find would be teacher noise== |
| re-query 20 rows bypassing cache | ≥ 95% identical | FAIL | determinism |
| projected cost (3 arms × 5 seeds × 2k + test_llm + pilot) × #predicates × $/call | ≤ cap | FAIL | |
| teacher positive rate by Civil soft-label bin | report | INFO | how the teacher handles 0.3–0.7 annotator-disagreement rows |
| prompt hash | frozen | FAIL on drift | |

The pilot also gives F1_LLM at population prevalence, the number Chung's gate compares against.

---

## Step 6 · Shared loop × 3 arms × 5 seeds → C6

> [!abstract] In plain words
> This is the experiment itself. For each predicate, each of the three samplers gets the same starting 100 random rows labelled by the LLM. Then it picks 50 more rows at a time, the LLM labels them, and the proxy is retrained on everything labelled so far. This repeats until 2,000 labels are spent. We save a copy of the proxy when it reaches 250, 500, 1,000 and 2,000 labels, so one run gives the whole "quality vs. labels" curve. The whole thing runs 5 times with different random seeds, with the same seed giving the same starting rows to all three samplers, so comparisons are like-for-like.
>
> A guard inspects every single batch before it goes to the LLM: right size, only pool rows, nothing labelled twice, budget not exceeded. Any violation stops the run instantly. At the end, one run is repeated from scratch and must produce exactly the same rows and labels.

> [!info]- Jargon: seed batch, paired seeds, rounds, nested budgets, snapshots
> - **Seed batch**: the first 100 rows, uniform random from the pool, drawn from the seed alone, so identical across arms. It gives AL and LTS a first model to score with. It replaces LTS's "iteration 1 random inside a cluster".
> - **Paired seeds**: for seed s, all three arms share the seed batch and the teacher cache. So "lts − random at seed s" removes the luck of the starting rows, and differences are estimated with less noise than comparing independent runs.
> - **Round**: one select → label → retrain cycle. Batch b = 50, so (2,000 − 100) / 50 = 38 adaptive rounds.
> - **Nested budgets**: instead of separate runs for B = 250, 500, 1,000, 2,000, we run one trajectory to 2,000 and take **snapshots** (saved LR coefficients) when the labelled count hits each B. The B = 500 result is exactly what a 500-budget run would produce, because the arm's choices up to 500 don't depend on the future. This costs a quarter of the LLM calls, and for `random` the first B rows of a random order *are* a uniform random sample of size B, so Chung's one-shot setting is reproduced exactly.

> [!info]- Jargon: balanced logistic regression, threshold 0.5, degenerate model
> - **Logistic regression (LR)**: learns weights w and bias b so that p(yes | x) = σ(w·x + b), where σ(z) = 1 / (1 + e^(−z)). Training minimises log-loss plus an L2 penalty ‖w‖²/(2C), with C = 1 (sklearn default). It is linear in the embedding, trains in milliseconds on 2,000 × 384, and is what Chung found best or tied (Table 13).
> - **`class_weight="balanced"`**: each class's loss is weighted by n / (2·n_class). With 20 positives and 980 negatives, each positive counts 25× and each negative ~0.51×, so the model can't win by predicting "no" for everything. Side effect: the fitted probabilities behave as if the classes were 50/50, so at threshold 0.5 the model **over-predicts positives** relative to the true rate: high recall, lower precision. That is why F1@0.5 isn't an upper bound (step 7).
> - **Threshold 0.5**: predict "yes" when p ≥ 0.5. It is Chung's default, kept for faithfulness.
> - **Degenerate model**: if the labelled set has no positives yet (likely for random on a 0.3% needle at small B), LR can't be trained, and a constant model that always says "no" is used and flagged. That *is* Chung's failure mode (SciFact), so it is recorded as a result, not an error.

> [!info]- Jargon: stratified active learning (strat_al)
> - **Active learning (AL)**: choosing which rows to label using the current model, instead of at random.
> - **Strata**: sub-populations sampled separately. Each round, strat_al scores *every* unlabelled pool row with the current proxy and splits them into "predicted yes" (p ≥ 0.5) and "predicted no". It draws 25 rows uniformly from predicted-yes (or all of them if fewer, topping up from the rest) and 25 from predicted-no. "Always sample the minority" is Chung's description. Uniform *within* the stratum (not top-scoring) is what makes it "stratified" rather than greedy.
> - Scoring the full pool each round is the cost Chung's Table 10 flags (~50,000× slower than random inside BigQuery). Here, with pre-computed embeddings and LR, it is one matrix-vector product (~0.2 s on 1.4M rows), but it is timed separately (`select_s`) so we can report it honestly.

> [!info]- Jargon: multi-armed bandit, Thompson sampling, Beta posterior, decay δ, reward, base model
> - **Multi-armed bandit**: a repeated choice among K options ("arms", here clusters) with unknown payoff. You must balance **exploitation** (pull the arm that looks best) against **exploration** (try arms you know little about, in case they're better).
> - **Beta posterior**: for each cluster i we keep a belief about its success rate θᵢ, the chance that pulling it produces a reward. With a Beta(α, β) prior and wᵢ wins / ℓᵢ losses observed, the belief is Beta(α + wᵢ, β + ℓᵢ). Mean = (α + wᵢ) / (α + β + wᵢ + ℓᵢ), and spread shrinks as wᵢ + ℓᵢ grows. α = β = 1 means a uniform prior ("no idea, anything from 0 to 1").
> - **Thompson sampling**: each round, draw one random θᵢ from every cluster's belief and pull the cluster with the largest draw. A cluster with a good record draws high most of the time (exploitation). A rarely-tried cluster has a wide belief, so it sometimes draws high and gets tried (exploration). Nothing to tune beyond the prior. LTS picked it over UCB following Chapelle & Li.
> - **Decay δ = 0.99**: after every update all wins and losses are multiplied by δ, so old evidence fades with a memory of roughly 1/(1−δ) = 100 updates. This lets the bandit move on once a cluster's good rows are used up. With only 38 rounds it barely bites, but it is kept for faithfulness.
> - **Inside the pulled cluster**: score its unlabelled rows with the base model, take the predicted positives (highest p first) up to 25 (`max_pos_frac` = 0.5), and fill the rest with random rows from the same cluster. That is LTS's "positives prioritised up to a maximum".
> - **Reward `improve`** (LTS): after retraining, compute the score on the gold dev set. Reward 1 if it beats the best score so far, else 0. We score with prevalence-weighted AP instead of LTS's F1 (decision 4).
> - **Base model**: the best-scoring model so far. LTS "restores the previous model" after a losing round. For us that means the *scoring* model used to pick rows stays the best one, while the labels from the losing round are still kept and used to train the final proxy (they were paid for).
> - **Reward `yield`** (ablation): reward = fraction of the batch the teacher labelled positive. It needs no gold dev set at all, so it is a fully label-free LTS.
> - **Pulls per arm**: 38 rounds / K = 10 clusters ≈ 3.8 tries per cluster. K = 20 would give ≈ 1.9, too thin for any bandit, which is why K = 10 was chosen and K = 20 is only an ablation.

> [!info]- Jargon: LoopGuard, bit-identical rerun
> - **LoopGuard**: runs between `select` and the LLM call every round. It raises immediately (not at end of step), because a single bad batch means the arm is broken and spending further budget is waste.
> - **Bit-identical rerun**: `lts`, seed 0, is run a second time without the guard. Its selected ids and labels must match exactly. This proves the randomness is fully controlled by the seed (NumPy `default_rng([seed, crc32(arm name)])`) and nothing depends on dict order, thread timing, or the cache state.

**In:** pool X + ids (no gold), clusters, teacher, dev (LTS only). **Out:** `labelled.parquet` (row ids + teacher labels in order, per arm/seed), `rounds.parquet` (timings, cluster pulled, reward, positives found), student snapshots.

```
round 0   seed batch: 100 uniform rows, IDENTICAL for all arms at a given seed  -> label -> fit LR
round r   b = 50: sampler.select(PoolView) -> guard -> teacher -> refit LR on all labels -> sampler.observe
snapshot  at 250 / 500 / 1,000 / 2,000 labels (nested: B=500 is the prefix of the B=2,000 trajectory)
```

- **Nested budgets** instead of separate runs per B: same information, a quarter of the LLM calls, and paired curves. For `random` the prefix of a random permutation *is* a random sample of size B, so Chung's one-shot setting is reproduced exactly.
- **Shared seed batch**: LTS's iteration 1 is random from a cluster and Chung AL needs a first model; a common global random seed batch gives both a starting model and makes seeds paired across arms.
- **Student**: `LogisticRegression(C=1, class_weight="balanced", lbfgs, max_iter=2000)`, threshold 0.5. If the labelled set has one class (no positives yet) → constant model, flagged `degenerate`: that *is* Chung's failure mode, so it's recorded, not hidden.
- **`strat_al`**: score all unlabelled pool rows each round, `minority_frac = 0.5` of the batch uniform from p ≥ 0.5, rest uniform from p < 0.5, top up if the minority stratum is small. Chung gives no rounds/batch size, so they match LTS's.
- **`lts`**: θᵢ ~ Beta(1 + winsᵢ, 1 + lossesᵢ), pull argmax over clusters with unlabelled rows; inside the cluster take the top-p rows with p ≥ 0.5 up to 25, fill the rest randomly from the same cluster; retrain; reward 1 if prevalence-weighted **AP on dev** beats the best so far (that model becomes the scoring "base model"), else 0 and the base model is kept; decay all arms by δ = 0.99. Labels from losing rounds are kept (they're paid for). Baseline = seed-batch model's score (LTS: 0.5 until a first model exists).
- Timing per round: `select_s` (sampler only, Chung Table 10's axis), `label_s`, `fit_s`.

**C6 checks** (`checks.LoopGuard` per round, raises immediately; `checks.check_run` per trajectory)

| Check | Severity |
|---|---|
| PoolView has no gold attribute | FAIL |
| seed batch identical across arms for a seed; contains no test/dev row | FAIL |
| batch size == b; positions in pool range; no duplicates; no already-labelled row | FAIL |
| cumulative labels ≤ budget; selected rows ∉ test ∪ dev | FAIL |
| requests == max budget; no row labelled twice; snapshot at every budget | FAIL |
| positives found monotone; bandit pulls == adaptive rounds | FAIL |
| student non-degenerate at final budget | WARN (it's a result, e.g. random on SciFact) |
| rerun of `lts` seed 0 → bit-identical ids + labels | FAIL |

---

## Step 7 · Evaluate → C7

> [!abstract] In plain words
> Each saved proxy is graded twice, once the way each paper grades.
> - **LTS-style**: on the full test set, against true answers. How many real positives does it catch (recall), how many of its "yes" answers are right (precision), and their balance (F1)?
> - **Chung-style**: on the small LLM-labelled test sample. Is the proxy within 0.1 F1 of the LLM itself? If yes, Chung's system would *accept* the proxy. If no, it would fall back to the LLM for the whole table.
>
> We also grade how good the sampler was at its own job (true positives found per LLM call), and train a "cheating" reference proxy on *all* true answers in the pool to know the best this proxy type could ever do. If any arm beats that reference by a clear margin, something leaked, and the check fails.

> [!info]- Jargon: precision, recall, F1, macro-F1, F1@0.5, AP, why AP for rare classes
> - **Precision** = TP / (TP + FP): of the rows the proxy says yes to, the share truly positive. **Recall** = TP / (TP + FN): of all true positives, the share it catches.
> - **F1** = 2·P·R / (P + R), the harmonic mean, which is low if either is low. "Positive-class F1" (LTS's metric) treats "yes" as the class of interest.
> - **Macro-F1**: the average of F1 for the yes-class and the no-class (Chung's tables). With 99.7% negatives, the no-class F1 is ≈ 1 for any sane model, so macro-F1 hides needle failures (a proxy that finds zero threats still scores ≈ 0.5). We report both, but positive-class F1 is primary for needles.
> - **F1@0.5**: F1 after thresholding the proxy's probability at 0.5. It depends heavily on calibration (see balanced LR above).
> - **AP (average precision)**: the area under the precision–recall curve, computed over *all* thresholds. It answers "how well does the score rank positives above negatives?" without picking a threshold. Random scoring gives AP ≈ π (0.003 for threat), and perfect gives 1. Unlike ROC-AUC it is dominated by the top of the ranking, which is what matters when positives are rare. ROC-AUC can be 0.95 while precision at any useful recall is poor.
> - **Weighted metrics**: on test_llm (enriched), every metric uses the importance weights from step 3, so it estimates the population value.

> [!info]- Jargon: relative accuracy, gate, ceiling, leakage tripwire, anchor, paired bootstrap
> - **F1_LLM**: the teacher's own F1 against gold on test_llm. It is the reference Chung compares to.
> - **Relative accuracy** = F1_proxy / F1_LLM (Chung reports it in Table 5, e.g. 1.006 on Toxic Conversations). Above 1 means the proxy beat its own teacher against the truth, which happens because LR smooths out some label noise.
> - **Gate (Chung Definition 4.1)**: accept the proxy if |τ(proxy) − τ(LLM)| ≤ t with t = 0.1, otherwise fall back to the LLM. We use positive-class F1 as τ and report the macro-F1 version too. Chung's *online* gate scores on the LLM-labelled training sample itself, which can't distinguish arms, so we use the held-out test_llm.
> - **Gold-trained ceiling**: LR (same settings) trained on gold labels of the entire pool (≤ 200k rows, all positives kept). It is the best this embedding + student combination can do with unlimited perfect labels.
> - **Leakage tripwire**: if an arm's test AP exceeds the ceiling's AP by more than 0.03, FAIL, because an arm with 2,000 noisy labels shouldn't beat 100k+ perfect ones on ranking. It uses AP, not F1@0.5: the ceiling LR, trained at the natural 0.3–2% rate with balanced weights, over-predicts at 0.5, so a proxy trained on an enriched sample can legitimately beat its F1@0.5. The smoke test showed exactly this (below).
> - **Anchor check**: on anchor predicates, random at 2k labels should reach relative accuracy ≥ 0.85 (Chung got 1.006). If it doesn't, suspect our pipeline before concluding anything about needles.
> - **Paired bootstrap CI**: resample test rows (and seeds) with replacement thousands of times, recompute "arm − random" each time, and take the 2.5th–97.5th percentiles. "Paired" = the same resampled rows for both arms, so shared difficulty cancels out.

Two views, one per paper (`evaluate.evaluate_snapshot`):

| View | Rows | Metrics |
|---|---|---|
| **LTS** | full `test`, gold | positive-class F1, P, R, AP, AUC, macro-F1 |
| **Chung** | `test_llm`, prevalence-weighted | F1_proxy vs F1_LLM (teacher vs gold), relative accuracy = F1_proxy / F1_LLM, ==gate: \|F1_proxy − F1_LLM\| ≤ 0.1== (Def. 4.1), proxy-vs-teacher agreement F1 |
| **Sampler** | labelled set | gold positives found per LLM call, teacher positives found, `select_s` |
| **Ceiling** | pool gold → test | LR trained on all pool gold (≤ 200k rows): the best this embedding + student can do |

Chung's gate is evaluated offline on test_llm (his online variant scores on in-sample LLM labels, which can't separate arms).

**C7 checks** (`checks.check_eval`)

| Check | Threshold | Severity | Why |
|---|---|---|---|
| no labelled row is a test row | 0 | FAIL | |
| all (arm × seed × budget) cells present | 3 × 5 × 4 | FAIL | |
| metrics finite | | FAIL | |
| **leakage tripwire**: arm test AP > ceiling AP + 0.03 | none | FAIL | uses AP, not F1@0.5 (see smoke test below) |
| seed std of test F1 | ≤ 0.10 | WARN | add seeds if tripped |
| anchor: `random` rel. acc at 2k on anchor predicates | ≥ 0.85 | WARN | Chung Toxic Conversations: proxy 0.653 vs LLM 0.648 (1.006). If our random arm can't reproduce that, suspect the pipeline before the science |
| teacher parse failures over the study | ≤ 1% | FAIL | |
| ledger (billed calls, tokens, latency) | report | INFO | |

---

## Step 8 · Report

> [!abstract] In plain words
> The final write-up is a handful of charts and one table. For each question: how fast does each sampler's proxy get good as we spend more LLM labels? How many real positives did each sampler find per dollar? At which budget does each sampler first pass Chung's "good enough to replace the LLM" bar? What did it all cost? The headline we are hoping to show (or refute) is *"random fails the bar on the rare predicates, LTS or AL passes it"*.

1. **F1 vs LLM labels** (250 → 2k), one panel per predicate, mean ± 95% CI over 5 paired seeds, ceiling and F1_LLM as horizontal lines.
2. **Gold positives found per LLM call** per arm (the LTS problem definition: S_pos/S_neg ≫ N_pos/N_neg).
3. **Gate table**: per predicate × budget, which arms pass |F1_proxy − F1_LLM| ≤ 0.1. Headline we're looking for: "random fails the gate on SciFact / threat at B, TS or AL passes": a smarter sampler turns an LLM fallback into a proxy win.
4. **Cost**: billed calls, $ (tokens × price), sampling seconds per arm (Chung Table 10 analogue), LTS's 1,000 dev gold labels shown as an extra cost line.
5. Paired differences (arm − random) with paired bootstrap CIs over test rows × seeds.

---

## Harness validation (synthetic, no API calls)

> [!abstract] In plain words: what the smoke test is, and what it is not
> The **smoke test** is a dress rehearsal. It runs the entire pipeline, steps 2–7, every checkpoint, all three samplers, on *fake data we generated ourselves*, with a *fake teacher* that answers from the known truth with a controlled error rate. Nothing is sent to Gemini, nothing costs money, and it takes ~25 seconds on a laptop CPU. The name comes from hardware testing: switch it on and see whether smoke comes out.
>
> ==It validates the code, not the science.== Because we built the fake data, we know exactly what should happen, so we can tell whether the plumbing works: splits don't leak, budgets are respected, reruns are identical, metrics compute. The F1 numbers it prints describe a toy world with 25 artificial topics and are **not results about Jigsaw, CUAD or SciFact**.
>
> The **fault-injection tests** are the other half: they deliberately break one thing at a time and confirm the matching alarm goes off. A checkpoint that never fails proves nothing. One that fails exactly when it should is worth trusting.

> [!info]- How the synthetic haystack is built (`tests/synthetic.py`)
> - 40,000 rows, 384-d. 25 random "topic" directions; each row = its topic direction + small Gaussian noise, re-normalised. That mimics clusters in embedding space.
> - Positives: 15% of rows in 3 "needle topics", 0.1% elsewhere → overall ≈ 1.9%. Positive rows are nudged along one hidden direction u (+0.25·u), so a linear model *can* learn them.
> - Text = 12 random words per row, so there is no lexical shortcut (the C2 shortcut check passes).
> - Simulated teacher: flips a gold "yes" to "no" with probability 10% (FNR) and a "no" to "yes" with 0.3% (FPR), deterministically per row id, so reruns match.
> - Two variants: **flat** (every row its own group) and **grouped** (blocks of 40 rows share a group, like chunks of a contract), to exercise both split paths.
> - Config: 2 seeds, budgets 250 / 500 / 1,000, K = 10 clusters (smaller than the real study, to run fast).

> [!info]- Reading `smoke/smoke_summary.csv` (mean over the 2 seeds)
> | Column | Meaning |
> |---|---|
> | `arm`, `budget` | sampler and number of teacher labels spent |
> | `test_f1` | positive-class F1@0.5 against gold on the full synthetic test split |
> | `test_ap` | average precision on the same split (threshold-free) |
> | `gold_pos_found` | how many truly positive rows the sampler got labelled, i.e. how good it was at finding needles |
> | `rel_acc` | F1_proxy / F1_LLM on test_llm (Chung's relative accuracy) |
> | `gate_pass` | share of seeds where \|F1_proxy − F1_LLM\| ≤ 0.1 |
> | `select_s` | seconds spent choosing rows (excludes labelling and training) |
> | `dataset` | `synthetic/flat` or `synthetic/grouped` |
>
> `gate_pass` is 0 everywhere *by construction*: the simulated teacher is almost perfect (F1 ≈ 0.96 at population prevalence), so a proxy would need F1 ≥ 0.86 to pass, which none reaches at 1k labels in this toy setup. With a real LLM the teacher is noisier and the gate becomes informative. `smoke/smoke.log` is the full printed checkpoint log (every PASS/WARN line).

`python -m tests.run_smoke` runs steps 2–7 on a synthetic 40k-row haystack (25 topics, positives in 3, ~1.9% prevalence) with a simulated teacher (FNR 10%, FPR 0.3%), flat and grouped variants, 2 seeds, budgets 250/500/1k. Result: **146 checks PASS, 0 FAIL**, 2 expected WARNs (seed variance with 2 seeds), ~25 s on CPU. Log and table: `pipeline/smoke/`.

`python -m tests.test_harness` breaks one thing at a time; all 7 are caught:

| Injected bug | Caught by |
|---|---|
| embeddings × 1.3 (not normalised) | C1 norm |
| npy rows reversed vs parquet | C1 re-encode spot check |
| one row of a test contract moved to pool | C3 group leakage |
| split seed changed after freeze | C3 frozen hashes (5 fails) |
| teacher 3% FPR at 0.3% prevalence | C5 precision at prevalence |
| sampler re-selects labelled rows | C6 guard |
| loop handed the full dataset instead of the pool | C6 guard (seed batch hits a test row) |

The smoke test already earned its keep twice:
- My first leakage tripwire used F1@0.5 and **fired on a clean run**: the balanced LR trained on all pool gold over-predicts at 0.5 when positives are rare (ceiling P 0.58 / R 0.95), so an AL-trained model legitimately beat its F1. Switched the tripwire to AP. Same issue will hit real data, see decision 7.
- Synthetic flat, test F1 at 1k labels: random 0.45, strat_al 0.75, lts 0.30, even though LTS found 8× more positives than random (126 vs 15.5). Diagnosis: the LTS labelled set had only 82 negatives inside the positive-rich topics vs 337 for AL, and all 530 of LTS's test false positives sat in those topics. The proxy learned "topic ⇒ positive". ==Synthetic data is not evidence==, but it names a mechanism to watch on real data: **LTS mines positives, AL also mines hard negatives**. `ts_fill="global"` didn't fix it on synthetic data; the improvement reward also fires on negative-only batches early on, so the bandit barely exploits in 18 rounds.

---

## Deviations from the papers (and why)

> [!abstract] In plain words
> Neither paper's exact setup can be copied. LTS fine-tunes a BERT model and uses GPT-4. Chung runs inside BigQuery with Google's own embeddings, and several key settings are unstated. This table lists every place we differ and the reason. Most deviations exist to keep the three samplers on identical footing, so the comparison isolates the sampler.

| Paper does | We do | Reason |
|---|---|---|
| LTS: fine-tuned BERT / CLIP+MLP student | LR on frozen bge | isolates the sampler as the only variable; it's Chung's student; LTS Table 3 suggests fine-tuning is what makes it slow |
| LTS: BERTopic clusters, K unstated | k-means K=10 | no noise arm; K must be small relative to 38 pulls |
| LTS: GPT-4 few-shot + rationales | Gemini Flash zero-shot, same for all arms | Chung's teacher; few-shot only if pilot fails |
| LTS: 200 × 10 iterations | 100 seed + 50 × 38 | more bandit pulls at the same budget; LR refit is ms |
| LTS: reward on F1 vs gold val | weighted AP on dev (F1 = config option) | F1@0.5 is noisy at needle prevalence; AP is threshold-free |
| LTS: iteration 1 random within a cluster | shared global random seed batch | paired seeds across arms |
| Chung: Gecko 768-d | bge-small 384-d | done; expect lower absolute numbers (Chung: weakest embedder did worst) |
| Chung: online gate on in-sample LLM labels | offline gate on test_llm | in-sample can't compare arms |
| Chung AL: rounds/batch unstated | 50/round, minority_frac 0.5 | match LTS |
| Chung: SMOTE when ≤ ~100 minority | balanced weights only | keep student identical; SMOTE = ablation |

---

## Cost and runtime estimate

> [!abstract] In plain words
> Almost all the money goes to the LLM, and almost all the time goes to waiting for the LLM. Training proxies, clustering and scoring are seconds on a CPU. The estimate below is an upper bound, since the shared cache means rows picked by several samplers are paid for once.

Per predicate: 3 arms × 5 seeds × 2,000 = 30k requests (billed less: the seed batch is shared across arms, overlaps are cached) + test_llm ≤ 2k + pilot 500 + 20 repeats ≈ **≤ 32.5k calls**. Up to six predicates → **≤ ~195k calls**. At ~500 input tokens/row average (Jigsaw ~300, CUAD/SciFact ~700) that's ~100M input + ~2M output tokens: roughly **$35–50 at Gemini 2.5 Flash list price** ($0.30 / $2.50 per M); ==verify current pricing before committing==. The adaptive loop is sequential (38 rounds), so Batch API only fits test_llm and pilot. Wall-clock is dominated by teacher latency: ~38 rounds × 50 calls, 8 workers ≈ 5 min per trajectory → ~75 min per predicate cold, much less with cache hits. Everything else (LR fits, full-pool AL scoring on 1.4M rows, k-means) is seconds on CPU.

---

## How to run (Colab)

> [!abstract] In plain words
> Run one predicate in two stages: first up to the teacher pilot (cheap, ~500 LLM calls) and read the pilot checks, then the full experiment. Because answers are cached and splits are frozen, the second call doesn't repeat the pilot's cost, and anything that changed between the two calls fails loudly.

```python
import sys; sys.path.insert(0, "/content/drive/MyDrive/p6/pipeline")   # copy of pipeline/
from p6.config import ExperimentConfig, PREDICATES
from p6.data import load_embeddings, build_jigsaw
from p6.teacher import LabelCache, GeminiTeacher
from p6.pipeline import run_predicate

cfg = ExperimentConfig()                                   # defaults = the spec in this doc
df, X = load_embeddings(".../jigsaw_train.npy", ".../jigsaw_train.parquet", "id")
b = build_jigsaw(df, X, "threat")
spec = PREDICATES["jigsaw/threat"]
cache = LabelCache("/content/drive/MyDrive/p6/labels.sqlite")   # ONE cache for the whole study
teacher = GeminiTeacher(spec.key, spec.description, cache, model="gemini-2.5-flash", workers=8)

h, sp = run_predicate(b, spec, cfg, teacher, ".../runs/jigsaw_threat", stop_after="C5",
                      usd_per_call=0.00025, usd_cap=60, n_predicates_in_study=6)   # stop, read the pilot
h, df = run_predicate(b, spec, cfg, teacher, ".../runs/jigsaw_threat",
                      usd_per_call=0.00025, usd_cap=60, n_predicates_in_study=6)   # full run, cache reused
```
`stop_after="C3"` or `"C5"` lets you gate on the pilot before spending the arm budget. Reruns reuse the cache and the manifest, so anything that changed is a FAIL, not a silent difference. Requires `pip install google-genai scikit-learn pandas pyarrow`. The Gemini path is written against the `google-genai` SDK but **untested here (no API key in my environment)**; everything else ran.


---

## Glossary (A–Z, with where each term is explained in depth)

| Term | One-line meaning | Explained in |
|---|---|---|
| AP (average precision) | Area under the precision–recall curve, threshold-free; random = prevalence | Step 7 |
| Anchor predicate | Common-positive predicate that should reproduce Chung's result | Step 2 |
| Arm | One sampler (random / strat_al / lts), or inside LTS a cluster the bandit can pull | Overview, Step 6 |
| Balanced LR | Logistic regression with class weights n/(2·n_c); over-predicts positives at 0.5 | Step 6 |
| Base model | Best-on-dev model so far, used by LTS to score rows | Step 6 |
| Beta posterior | Belief about a cluster's success rate, Beta(α + wins, β + losses) | Step 6 |
| Billed vs requests | Cache misses actually paid vs labels an arm asked for | Step 5 |
| Bundle | Aligned ids / X / gold / groups / text for one predicate | Step 2 |
| Ceiling (gold-trained) | LR trained on all pool gold; best case for this student | Step 7 |
| Cohen's κ | Agreement corrected for chance | Step 5 |
| Cosine similarity | Dot product of unit vectors | Step 1 |
| Decay δ | Multiplies bandit wins/losses each round so old evidence fades | Step 6 |
| Degenerate model | Constant "no" model when no positives are labelled yet | Step 6 |
| Enriched sample + importance weights | Positive-heavy sample, re-weighted to population prevalence | Step 3 |
| F1 / macro-F1 / F1@0.5 | Harmonic mean of P and R; class-averaged; at threshold 0.5 | Step 7 |
| FAIL / WARN | Aborting vs logged check | Diagram |
| Freeze / manifest / hash | Values recorded on first run and asserted on reruns | Diagram |
| Gate | Chung's accept rule \|F1_proxy − F1_LLM\| ≤ 0.1 | Step 7 |
| Gold vs teacher labels | True benchmark answers vs LLM answers | Overview, Firewall |
| Hadamard product | Element-wise product; sums to the cosine | Step 2 |
| Label cache | SQLite store of every teacher answer, keyed by row + prompt | Step 5 |
| Leakage / tripwire | Test information reaching training; the AP-vs-ceiling alarm | Steps 3, 7 |
| Lexical shortcut | One keyword solves the predicate | Step 2 |
| Lift | Cluster positive rate / pool positive rate | Step 4 |
| LoopGuard | Per-batch invariant checker that aborts immediately | Step 6 |
| Nested budgets / snapshots | One trajectory to 2k, proxies saved at 250 / 500 / 1k / 2k | Step 6 |
| Paired seeds / paired bootstrap | Same random start across arms; CI on differences | Steps 6, 7 |
| PoolView | Gold-free object samplers receive | Firewall |
| Precision at prevalence | Teacher precision recomputed at the real positive rate | Step 5 |
| Prevalence π | Fraction of positive rows | Step 2 |
| Recall@K | Share of gold pairs kept by the SciFact top-K pre-filter | Step 2 |
| Relative accuracy | F1_proxy / F1_LLM | Step 7 |
| ROC-AUC | P(random positive scored above random negative) | Step 2 |
| Rule of three | 0 events in n → 95% upper bound ≈ 3/n | Step 5 |
| Seed batch | Shared first 100 random labels per seed | Step 6 |
| Smoke test | Synthetic dress rehearsal validating code, not science | Harness validation |
| Spherical k-means | k-means on unit vectors = clustering by cosine | Step 4 |
| Stratified split / StratifiedGroupKFold | Positive-rate-preserving split; also keeps groups whole | Step 3 |
| Strata / stratified AL | Predicted-yes vs predicted-no piles, sampled separately | Step 6 |
| Structured output, temperature 0, thinking budget | Teacher settings for deterministic, parse-free, cheap labels | Step 5 |
| Thompson sampling | Draw from each arm's belief, pull the max | Step 6 |
| TPR / FPR | Teacher's hit rate on positives / false-alarm rate on negatives | Step 5 |

---

## Decisions (fixed 2026-11-19)

> [!abstract] In plain words
> These were the choices that change *what the study claims*. Daniel signed off on 2026-11-19. They are now encoded in `p6/config.py` (`STUDY_PREDICATES`, `STUDY_USD_CAP`, `FIRST_RUN`, `ABLATIONS`, `n_clusters = 10`). Everything else is a technical default in the same file.

| # | Decision | Chosen | Why |
|---|---|---|---|
| 1 | Predicate set | **civil/toxicity** (Chung anchor), **jigsaw/toxic** + **jigsaw/threat**, **one CUAD clause**, **scifact/evidence**. jigsaw/identity_hate only if budget remains | Civil Comments is the source of Toxic Conversations. The two Jigsaw predicates share a corpus, so together they isolate rarity (9.6% vs 0.3%) |
| 2 | SciFact | `(claim, abstract)` pairs over the top-100 cosine candidates, **conditional on recall@100 ≥ 0.95**. If it falls short, re-encode the claims with the bge query instruction before raising K | Per-claim filters have ~1 positive. A pooled predicate isn't a natural filter |
| 3 | CUAD | **One** clause, chosen by the rule: chunk rate 1–5%, ≥ 60 contracts, no single-token shortcut, gold-CV AUC ≥ 0.8, teacher κ ≥ 0.6 | A second clause doubles the cost for little extra evidence |
| 4 | LTS reward | **`improve` + prevalence-weighted AP on dev** as the main variant. **`yield`** is the one ablation. The literal-F1 reward is dropped | `yield` removes LTS's dependence on 1,000 gold labels, which is the more interesting question |
| 5 | K, batch | **K = 10**, b = 50 → ~3.8 pulls per cluster. **K = 20 once on jigsaw/threat** as an ablation | The smoke test showed the bandit barely exploiting at ~2 pulls per arm |
| 6 | Seeds | **5 paired**. Go to 10 only if C7's seed-std WARN fires | |
| 7 | Threshold | **F1@0.5 + AP**. No dev-tuned threshold | Tuning on dev would give every arm gold access |
| 8 | Teacher | **`gemini-2.5-flash` pinned**, zero-shot, thinking off. If it is deprecated when the study starts, use the current Flash and record the id | Matches Chung. Open model stays a labeler ablation |
| 9 | Cost cap | **$60** (`STUDY_USD_CAP`). C5 refuses to start a predicate that projects over it | |
| 10 | Hard-negative LTS variant | **Deferred** until the first real predicate shows whether the synthetic hard-negative pattern holds | |

**Run order:** jigsaw/threat to C5 first (`stop_after="C5"`, ~500 teacher calls). Read the pilot, then run it fully, plus the `lts_yield` and `lts_k20` ablations. Then the other four predicates. CUAD needs the clause table and SciFact needs the recall@100 check before their own runs.

Basically: freeze data and splits, prove the teacher on a pilot, then run three samplers through one guarded loop that cannot see gold, cannot overspend, and must reproduce Chung's anchor before we believe anything it says about needles.

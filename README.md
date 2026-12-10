# Big Data Final Project: cheap LLM labels for rare-positive filters (Project 6, team Dayummmm)

We study how to spend a fixed budget of LLM "teacher" labels to train a cheap proxy classifier for a semantic filter
(for example "this comment contains a threat"). Three samplers pick which rows the teacher labels:

- **Random** (Chung et al.'s default for AI.IF)
- **Stratified active learning** (Chung et al.)
- **LTS**, a Thompson-sampling bandit over k-means clusters (Barbosa et al.), K=10, with two rewards: the original
  dev-AP reward (needs 500 gold dev labels) and a gold-free yield reward (share of teacher positives in the batch);
  plus a K=20 ablation

Each arm runs on five predicates with prevalence from 0.30% to 9.58% (Jigsaw threat, SciFact evidence, CUAD
Non-Compete, Jigsaw toxic, Civil Comments toxicity on all 1,804,874 rows), at budgets of 250 to 2,000 teacher labels,
over 5 paired seeds. Student: logistic regression (balanced class weights) on frozen bge-small-en-v1.5 embeddings.
Teachers: Gemini 3.5 Flash-Lite (main run) and Inkling Small (full rerun); a pilot also compares Nemotron 3 Ultra.
Total spend: $25.61.

Both of our studies share the same setup (embed each row with bge-small, train a logistic-regression proxy
on a small labelled sample, grade it against gold labels on a held-out test set) but fork on where the labels come
from:

- **[Track A](https://github.com/ak13744-Anjali/Daaaaayuuuummmm-big-data-final-project/tree/Track-A)** (this README):
  labels from a real LLM teacher (Gemini 3.5 Flash-Lite, repeated with Inkling Small). Searching samplers find 4–13×
  more true positives than random and improve F1, but no sampler wins everywhere.
- **[Track B](https://github.com/ak13744-Anjali/Daaaaayuuuummmm-big-data-final-project/tree/track-b/Project6B-Oracle-Study)**:
  labels from the datasets' human gold annotations, so sampling is tested without teacher errors. Greedy relevance
  feedback triples random sampling's average precision on Jigsaw threat; added exploration or a cluster bandit did
  not reliably improve on it.

Both tracks show that spending labels where positives are likely matters most when positives are rare. Their
protocols differ, so compare them qualitatively, not number for number.

## Repository layout

The code and results live on two branches, one per track.

### [`Track-A`](https://github.com/ak13744-Anjali/Daaaaayuuuummmm-big-data-final-project/tree/Track-A): real LLM teacher

```
.
├── notebooks/
│   ├── project6_study.ipynb        THE STUDY: cells 1–9, with their printed outputs
│   ├── embeddings/                 earlier embedding notebooks; not used by the results
│   └── run_pipeline_colab.ipynb    launcher for the earlier pipeline/ design; not used by the results
├── results/
│   ├── gemini_teacher/             main run (Cells 3–7)
│   │   ├── results.csv             raw: 340 rows (85 trajectories × 4 budgets)
│   │   ├── pilot.csv, gold_ceiling.csv
│   │   ├── tables/                 summary.csv, paired_vs_random.csv, teacher_pilot.csv, gold_ceiling.csv
│   │   ├── figures/                per predicate and overview plots
│   │   ├── yield_check/            Cell 6: LTS with the yield reward
│   │   └── teacher_compare/        Cell 7: Inkling and Nemotron vs Gemini on the pilot rows
│   ├── inkling_teacher/            full rerun with Inkling Small (Cells 8–9)
│   └── label_cache/                every teacher answer + spend ledger (labels.sqlite, labels_inkling.sqlite,
│                                   teacher_compare.sqlite); a rerun with these costs nothing
├── data/
│   ├── README.md                   every Cell 1 output, its size, and why it is not in git
│   └── cuad_clause.json            the CUAD clause used (Non-Compete) and its definition
├── pipeline/, docs/PIPELINE.md     earlier pipeline design and tests; not used by the results
└── pyproject.toml, uv.lock         dependencies (see "Installation and setup")
```

### [`track-b`](https://github.com/ak13744-Anjali/Daaaaayuuuummmm-big-data-final-project/tree/track-b/Project6B-Oracle-Study): gold-label oracle

Everything is in `Project6B-Oracle-Study/`, which has its own README and `REPRODUCE.md`.

```
Project6B-Oracle-Study/
├── src/                            data loaders, samplers (S0–S3, FAST-LTS), proxy, metrics, bootstrap
├── scripts/                        experiment entry points, repro.py, figure and table generators
├── configs/                        query paraphrases and run configurations
├── tests/                          offline tests
├── results/                        saved results per study (Jigsaw, Civil, 20NG, CUAD, diagnostics)
├── figures/                        plots generated from the saved results
├── analysis/                       S2 vs full-pool check; data and script for the paper's summary figures
├── repro/                          claim index, input checksums, run driver, cache manifest
├── docs/                           protocol, pre-registration, results package, reproducibility guide
├── MANIFEST.sha256                 checksums of the released files
├── pyproject.toml, uv.lock         dependencies for uv (see "Installation and setup")
└── requirements.txt, requirements.lock.txt   the same environment for pip
```

## Installation and setup

[uv](https://docs.astral.sh/uv/) is a tool that installs Python and every package this project needs into a private
folder (`.venv/`) inside the repo, so nothing touches the rest of your computer. The exact versions we used are
recorded in `uv.lock`, so everyone on the team gets the same setup.

You don't need uv for Colab; see [On Colab](#on-colab) below.

### 1. Install uv (once per computer)

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. Set up a track

Each track is its own uv project. Switch to its branch and run `uv sync` in its folder:

```bash
# Track A: Python 3.12 (the version Colab uses), from the repo folder
git switch Track-A
uv sync

# Track B: Python 3.13.7 (the exact environment its results were verified in)
git switch track-b
cd Project6B-Oracle-Study
uv sync
```

`uv sync` downloads the right Python and installs every package at the version in `uv.lock`. Run it again whenever
someone changes the packages.

### 3. Use it

Put `uv run` in front of any command to run it with the project's Python and packages:

| Track | To... | Run |
| --- | --- | --- |
| A | Open the notebooks and explore `results/` | `uv run jupyter lab` |
| A | Run the pipeline tests | `uv run pytest` |
| A | Run the synthetic smoke test (no API key, ~25 s) | `cd pipeline && uv run python -m tests.run_smoke` |
| B | Check the saved results against the paper's claims | `uv run python scripts/repro.py claims` |
| B | Run the offline tests (~1–5 min) | `uv run python -m pytest tests -q` |

Track A's study notebook reads its data from Google Drive, so the full study (Cells 1–9) only runs in Colab. Locally
you can read the notebook and its outputs, load the CSVs in `results/`, and run the tests. For Track B, first run
`export TOKENIZERS_PARALLELISM=false HF_HOME="$PWD/.hf_home"`; its `REPRODUCE.md` has every check and how to
regenerate the results.

### Adding a package

```bash
uv add seaborn                   # add a package to the project
uv add --group notebooks seaborn # Track A: only for notebook use
```

Commit the updated `pyproject.toml` and `uv.lock` so the rest of the team gets it on their next `uv sync`.

### Optional: Track A embedding notebooks

The notebooks in `notebooks/embeddings/` need PyTorch and FlagEmbedding (large downloads, GPU recommended):

```bash
uv sync --group embeddings
```

### On Colab

Track A runs on Colab without uv: don't run `uv sync` there. Colab already has most packages installed (including a GPU build of PyTorch), and the
notebook installs the few that are missing with `!uv pip install --system ...`. Just open the notebook and run it.

## How the results were produced

Everything in `results/` was produced by **one notebook, `notebooks/project6_study.ipynb`**, run top to bottom in
Google Colab (outputs are saved in the notebook). Data lives in a Google Drive folder `MyDrive/p6/`.

| Cell | What it does | Runtime | Cost | Writes (Drive `p6/`) | In this repo |
| --- | --- | --- | --- | --- | --- |
| 1 | Downloads Jigsaw, Civil Comments, CUAD, SciFact from Hugging Face; builds the 5 predicate tables; embeds them with bge-small (fp16, T4 GPU) | 30–60 min | $0 | `data/*.parquet`, `data/*.npy`, `data/scifact_cluster.npy`, `data/cuad_clause.json` | `data/cuad_clause.json` (the rest is too large, see `data/README.md`) |
| 2 | Study code: splits, teacher + label cache, samplers, loop, evaluation (definitions only) | 1 s | $0 | | |
| 3 | Teacher pilot on the eval sets (kappa, precision at prevalence, projected cost) | ~5 min | $0.36 | `labels.sqlite`, `results/pilot.csv` | `results/gemini_teacher/pilot.csv` |
| 4 | Full run: 85 trajectories (5 predicates × arms × 5 seeds), plus the gold-trained ceiling | 1.5–3 h | $8.19 | `results/results.csv`, `results/gold_ceiling.csv` | `results/gemini_teacher/` |
| 5 | Tables and figures | ~1 min | $0 | `results/tables/`, `results/figures/` | `results/gemini_teacher/tables/`, `figures/` |
| 6 | LTS with the yield reward on the 4 other predicates | ~20 min | $1.18 | `results/yield_check/` | `results/gemini_teacher/yield_check/` |
| 7 | Teacher comparison: Inkling Small and Nemotron vs Gemini on the pilot rows (OpenRouter) | ~5 min | $1.23 | `teacher_compare.sqlite`, `results/teacher_compare/` | `results/gemini_teacher/teacher_compare/`, `results/label_cache/teacher_compare.sqlite` |
| 8–9 | Full rerun with Inkling Small as the teacher, and the Gemini vs Inkling comparison | ~1.5 h | $14.65 | `labels_inkling.sqlite`, `results_inkling/` | `results/inkling_teacher/` |

Hard spend caps are enforced in code ($30 for Gemini, $25 for Inkling). The spend figures come from the label caches.

### Reproduce the numbers for (almost) $0

The label caches in `results/label_cache/` hold every teacher answer and its token counts. The study code looks up
each (predicate, model, row) in the cache before calling an API, so with the caches in place a rerun pays for nothing
except the one-call model probe in Cell 2.

1. Run Cell 1 in Colab on a T4 GPU (rebuilds `p6/data/`, $0).
2. Copy `results/label_cache/labels.sqlite`, `labels_inkling.sqlite` and `teacher_compare.sqlite` into `MyDrive/p6/`.
3. Add Colab secrets `BIG_DATA` (Gemini API key) and, for Cells 7–9, `OPENROUTER` (OpenRouter key). Never commit keys.
4. Run Cells 2–9 in order. In a fresh session, run `drive.mount` before Cell 2.

Packages (all preinstalled in Colab except `google-genai` and `openai`, which the notebook installs with
`!uv pip install --system`): torch, transformers, scikit-learn, pandas, numpy, pyarrow, matplotlib, google-genai,
openai. The full list is in `pyproject.toml`.

## Where to look for results

- Headline tables: `results/gemini_teacher/tables/summary.csv` (mean ± sd per predicate, arm and budget) and
  `results/gemini_teacher/tables/paired_vs_random.csv` (seed-paired gains over random)
- LTS with the yield reward: `results/gemini_teacher/yield_check/summary_at_2000.csv`
- Teacher comparison: `results/gemini_teacher/teacher_compare/` and `results/inkling_teacher/compare_vs_gemini/`
- Per-row raw results: `results/*/results.csv` (columns: predicate, arm, seed, budget, f1, precision, recall, ap,
  gold_pos_found, teacher_pos_found, f1_proxy_eval, f1_llm, gate_pass, select_s)

## References

1. Y. Chung, R. Desai, J. He, Y. Xiao, T. Hottelier, Y.-L. Kom Samo, P. Khadilkar, X. Chen, S. Idicula, F. Özcan,
   A. Halevy and Y. Papakonstantinou. 2026. [100x Cost & Latency Reduction: Performance Analysis of AI Query
   Approximation using Lightweight Proxy Models](https://doi.org/10.1145/3802002). Proc. ACM Manag. Data 4, 3 (SIGMOD).
2. J. Barbosa, U. Gondhali, G. Petrossian, K. Sharma, S. Chakraborty, J. Jacquet and J. Freire. 2025.
   [A Cost-Effective LLM-based Approach to Identify Wildlife Trafficking in Online
   Marketplaces](https://doi.org/10.1145/3725256). Proc. ACM Manag. Data (SIGMOD '25).
3. O. Chapelle and L. Li. 2011. [An Empirical Evaluation of Thompson
   Sampling](https://papers.nips.cc/paper_files/paper/2011/hash/e53a0a2978c28872a4505bdb51db06dc-Abstract.html).
   NeurIPS 2011.
4. H. Dai et al. 2024. [UQE: A Query Engine for Unstructured Databases](https://arxiv.org/abs/2407.09522). NeurIPS 2024.
5. L. Patel et al. 2025. [Semantic Operators and Their Optimization (LOTUS)](https://arxiv.org/abs/2407.11418). PVLDB 18.
6. C. Coleman et al. 2022. [Similarity Search for Efficient Active Learning and Search of Rare Concepts
   (SEALS)](https://arxiv.org/abs/2007.00077). AAAI 2022.
7. P. Lesci and A. Vlachos. 2024. [AnchorAL: Computationally Efficient Active Learning for Large and Imbalanced
   Datasets](https://arxiv.org/abs/2404.05623). NAACL 2024.
8. Jigsaw Toxic Comment Classification Challenge (159,571 Wikipedia comments), via Hugging Face: Track A
   [thesofakillers/jigsaw-toxic-comment-classification-challenge](https://huggingface.co/datasets/thesofakillers/jigsaw-toxic-comment-classification-challenge),
   Track B [tasksource/jigsaw_toxicity](https://huggingface.co/datasets/tasksource/jigsaw_toxicity) (pinned revision).
9. Civil Comments (CC0), via Hugging Face: [google/civil_comments](https://huggingface.co/datasets/google/civil_comments).
10. D. Hendrycks, C. Burns, A. Chen and S. Ball. 2021. [CUAD: An Expert-Annotated NLP Dataset for Legal Contract
    Review](https://arxiv.org/abs/2103.06268). NeurIPS Datasets and Benchmarks (CC BY 4.0).
11. SciFact, as distributed in the [BEIR](https://arxiv.org/abs/2104.08663) benchmark collection:
    [BeIR/scifact](https://huggingface.co/datasets/BeIR/scifact).
12. BAAI. bge-small-en-v1.5 text embedding model: [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5).
13. Google. Gemini 3.5 Flash-Lite (`gemini-3.5-flash-lite`), via the [Gemini API](https://ai.google.dev/gemini-api/docs/models).
14. K. Lang. 1995. [NewsWeeder: Learning to Filter Netnews](https://doi.org/10.1016/B978-1-55860-377-6.50048-7).
    ICML 1995 ([20 Newsgroups](http://qwone.com/~jason/20Newsgroups/)).
15. L. Hubert and P. Arabie. 1985. [Comparing Partitions](https://doi.org/10.1007/BF01908075). Journal of
    Classification 2, 193–218.
16. J. Attenberg and F. Provost. 2010. [Why Label When You Can Search? Alternatives to Active Learning for Applying
    Human Resources to Build Classification Models Under Extreme Class Imbalance](https://doi.org/10.1145/1835804.1835859).
    KDD 2010.

## Citation

If you use this code, the label caches or the results, please cite:

```bibtex
@misc{wilburd2026sampling,
  title        = {{Sampling Strategies for Rare-Positive Semantic Filtering: Real-Teacher and Controlled Gold-Oracle Evaluations}},
  author       = {Malaya Wilburd and Daniel Ekong and Anjali Kesanapalli and Hari Varsha V},
  year         = {2026},
  howpublished = {CS-GY 6513 Big Data, NYU Tandon School of Engineering. Project 6, Track B: Proxy Models for Needle-in-a-Haystack Semantic Filters},
  note         = {Group 5 final project},
  url          = {https://github.com/ak13744-Anjali/Daaaaayuuuummmm-big-data-final-project}
}
```

## License

The code is released under the [MIT License](LICENSE). The datasets keep their own licenses (see References).

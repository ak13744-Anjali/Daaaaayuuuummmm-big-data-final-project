# Big Data Final Project: cheap LLM labels for rare-positive filters (Project 6, team Dayummmm)

We study how to spend a fixed budget of LLM "teacher" labels to train a cheap proxy classifier for a semantic filter
(for example "this comment contains a threat"). Three samplers pick which rows the teacher labels:

- **Random** (Chung default)
- **Stratified active learning** (Chung)
- **LTS**, a Thompson-sampling bandit over embedding clusters (K=10, dev-AP reward; ablations with a label-free yield reward and K=20)

Each arm is run on five predicates with prevalence from 0.3% to 9.6% (Jigsaw threat, SciFact evidence, CUAD Non-Compete,
Jigsaw toxic, Civil Comments toxicity), at budgets of 250 to 2,000 teacher labels, over 5 seeds. The main teacher is
Gemini Flash-Lite. A second run repeats the study with Inkling Small as the teacher, and a bonus check compares
teachers (Gemini, Inkling, Nemotron) on the same eval rows.

The full design, step-by-step checkpoints and glossary are in [docs/PIPELINE.md](docs/PIPELINE.md).

## Repository layout

```
.
├── docs/
│   └── PIPELINE.md                 design doc: diagram, 8 steps, checkpoint tables, decisions
├── pipeline/                       the pipeline package (run from this folder)
│   ├── p6/                         config, data builders, splits, clustering, teacher + label cache,
│   │                               samplers, loop, evaluation, checkpoints C0–C7
│   ├── tests/                      synthetic smoke run + fault-injection tests (no API key needed)
│   └── smoke/                      log and summary of the last smoke run (synthetic data, not results)
├── notebooks/
│   ├── project6_study.ipynb        main study notebook (runs all arms, makes tables and figures)
│   ├── run_pipeline_colab.ipynb    Colab launcher for the pipeline
│   └── embeddings/                 BGE embedding notebooks for CUAD, Civil Comments and SciFact
├── data/
│   ├── README.md                   what each dataset file is and where the large ones live
│   ├── cuad_clause.json            the CUAD clause chosen for the study (Non-Compete)
│   └── embeddings/scifact/         SciFact claim and corpus embeddings (.npy)
├── results/
│   ├── gemini_teacher/             main run: results.csv, summary/paired/gold-ceiling tables, pilot,
│   │   ├── figures/                per-predicate AP, F1, gain-over-random, needles-found, precision/recall,
│   │   │                           plus overview plots (AP/F1 at 2,000 labels, gate pass rate, sampler time)
│   │   ├── teacher_compare/        teacher quality comparison (Gemini vs Inkling vs Nemotron)
│   │   └── yield_check/            LTS with the label-free yield reward
│   ├── inkling_teacher/            same study with Inkling Small as teacher, and the Gemini vs Inkling comparison
│   └── label_cache/                teacher_compare.sqlite (cached teacher answers for the comparison)
├── requirements.txt
└── .gitignore
```

## Quick start

```bash
pip install -r requirements.txt
cd pipeline
python -m tests.test_harness    # expect: all fault-injection tests passed
python -m tests.run_smoke       # expect: all checkpoints PASS (synthetic data, ~25 s on CPU)
```

Real runs need `GEMINI_API_KEY` in the environment (the notebooks read it from Colab secrets). Never commit keys.
See "How to run" in [docs/PIPELINE.md](docs/PIPELINE.md) and `notebooks/project6_study.ipynb`.

## Where to look for results

- Headline tables: `results/gemini_teacher/tables/summary.csv` (mean ± sd per predicate, arm and budget) and
  `results/gemini_teacher/tables/paired_vs_random.csv` (seed-paired gains over random)
- Headline figures: `results/gemini_teacher/figures/overview/`
- Teacher comparison: `results/gemini_teacher/teacher_compare/` and `results/inkling_teacher/compare_vs_gemini/`
- Per-row raw results: `results/*/results.csv`

## Large files not in this repo

All parquet files are left out. GitHub also rejects files over 100 MB, and the Google Drive export used to build this repo is capped at 10 MB per file.
The raw datasets, most embeddings and the two main label caches are therefore kept in the team Google Drive
(`p6/` and `pipeline/p6/embeddings/`). [data/README.md](data/README.md) lists every one of them with its size and
where it goes if you want to drop it into your local checkout.

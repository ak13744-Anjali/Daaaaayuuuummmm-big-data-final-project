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

## How the results were produced

Everything in `results/` was produced by **one notebook, `notebooks/project6_study.ipynb`**, run top to bottom in
Google Colab (outputs are saved in the notebook). Data lives in a Google Drive folder `MyDrive/p6/`.

| Cell | What it does | Runtime | Cost | Writes (Drive `p6/`) | In this repo |
|---|---|---|---|---|---|
| 1 | Downloads Jigsaw, Civil Comments, CUAD, SciFact from Hugging Face; builds the 5 predicate tables; embeds them with bge-small (fp16, T4 GPU) | 30–60 min | $0 | `data/*.parquet`, `data/*.npy`, `data/scifact_cluster.npy`, `data/cuad_clause.json` | `data/cuad_clause.json` (the rest is too large, see below) |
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

Packages (all preinstalled in Colab except `google-genai`): torch, transformers, scikit-learn, pandas, numpy,
pyarrow, matplotlib, google-genai, openai. See `requirements.txt`.

## Repository layout

```
.
├── notebooks/
│   ├── project6_study.ipynb        THE STUDY: cells 1–9 above, with their printed outputs
│   ├── embeddings/                 earlier embedding notebooks (pre-restart, see "Earlier work"); not used by the results
│   └── run_pipeline_colab.ipynb    launcher for the earlier pipeline/ design; not used by the results
├── results/
│   ├── gemini_teacher/             = Drive p6/results/   (Cells 3–7)
│   │   ├── results.csv             raw: 340 rows (85 trajectories × 4 budgets)
│   │   ├── pilot.csv, gold_ceiling.csv
│   │   ├── tables/                 summary.csv, paired_vs_random.csv, teacher_pilot.csv, gold_ceiling.csv
│   │   ├── figures/                per predicate: f1, ap, positives_found, precision_recall, f1_vs_random;
│   │   │                           overview: f1/ap at 2,000, gate pass rate, selection time
│   │   ├── yield_check/            Cell 6: results_lts_yield.csv (80 rows), summary_at_2000.csv, paired_wins.csv
│   │   └── teacher_compare/        Cell 7: teacher_compare.csv
│   │   (summary.csv and paired_vs_random.csv at this level are older copies; use tables/)
│   ├── inkling_teacher/            = Drive p6/results_inkling/   (Cells 8–9)
│   │   ├── results.csv             raw: 420 rows (105 trajectories × 4 budgets)
│   │   ├── pilot.csv, gold_ceiling.csv
│   │   └── compare_vs_gemini/      summary_at_2000.csv, inkling_minus_gemini.csv, best_arm_by_ap.csv
│   └── label_cache/
│       ├── labels.sqlite           Gemini label cache + spend ledger (main run, pilot, yield check)
│       ├── labels_inkling.sqlite   Inkling label cache + spend ledger (rerun)
│       └── teacher_compare.sqlite  Inkling + Nemotron answers on the pilot rows (Cell 7)
├── data/
│   ├── README.md                   every Cell 1 output, its size, and why it is not in git
│   ├── cuad_clause.json            the CUAD clause used (Non-Compete) and its definition
│   └── embeddings/scifact/         earlier embeddings (pre-restart); not used by the results
├── pipeline/, docs/PIPELINE.md     earlier design (see "Earlier work"); not used by the results
├── requirements.txt
└── .gitignore
```

## Where to look for results

- Headline tables: `results/gemini_teacher/tables/summary.csv` (mean ± sd per predicate, arm and budget) and
  `results/gemini_teacher/tables/paired_vs_random.csv` (seed-paired gains over random)
- LTS with the yield reward: `results/gemini_teacher/yield_check/summary_at_2000.csv`
- Teacher comparison: `results/gemini_teacher/teacher_compare/` and `results/inkling_teacher/compare_vs_gemini/`
- Per-row raw results: `results/*/results.csv` (columns: predicate, arm, seed, budget, f1, precision, recall, ap,
  gold_pos_found, teacher_pos_found, f1_proxy_eval, f1_llm, gate_pass, select_s)

## Earlier work (kept for the record, not used by the results)

Before the final study the team built a larger design: `pipeline/` (a package with checkpoints C0–C7, fault-injection
tests and a synthetic smoke run), `docs/PIPELINE.md`, `notebooks/run_pipeline_colab.ipynb`, and separate embedding
notebooks in `notebooks/embeddings/` with their SciFact outputs in `data/embeddings/scifact/`. On 2026-11-25 the study
was rebuilt as the single notebook above, which recomputes all embeddings in Cell 1 (for SciFact it uses
claim–abstract pair features, not these per-document vectors). Nothing in `results/` comes from these files.

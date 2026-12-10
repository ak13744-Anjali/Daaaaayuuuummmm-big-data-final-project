# Track A: real-teacher label budgets for rare-positive filters (Big Data final project, Group 5)

This branch holds **Track A** of the Group 5 final project (NYU Big Data, Project 6): proxy models for
needle-in-a-haystack semantic filters, trained on labels from a **real LLM teacher**. Everything here (code, notebook,
results, label caches) belongs to Track A.

Track A asks how to spend a fixed budget of LLM teacher labels to train a cheap proxy classifier for a semantic filter
(for example "this comment contains a threat"). Three samplers pick which rows the teacher labels:

- **Random** (Chung et al.'s default for AI.IF)
- **Stratified active learning** (`strat_al`, Chung et al.)
- **LTS**, a Thompson-sampling bandit over k-means clusters (Barbosa et al.), K=10, with two rewards: the original
  dev-AP reward (`lts`, needs 500 gold dev labels) and a gold-free yield reward (`lts_yield`, share of teacher
  positives in the batch); plus a K=20 ablation on Jigsaw threat

Each arm runs on five predicates with prevalence from 0.30% to 9.58% (Jigsaw threat, SciFact evidence, CUAD
Non-Compete, Jigsaw toxic, Civil Comments toxicity on all 1,804,874 rows), at budgets of 250 to 2,000 teacher labels,
over 5 paired seeds. Student: logistic regression (balanced class weights) on frozen bge-small-en-v1.5 embeddings.
Teachers: Gemini 3.5 Flash-Lite (main run, thinking minimal) and Inkling Small (full rerun); a pilot also compares
Nemotron 3 Ultra. Total spend: $25.61.

## Headline results (budget 2,000, Gemini teacher, mean over 5 seeds)

| Predicate | Random AP | strat_al AP | LTS AP | LTS-yield AP | Best arm (Gemini) | Best arm (Inkling) |
|---|---|---|---|---|---|---|
| Jigsaw threat | 0.222 | 0.395 | 0.432 | **0.439** | lts_yield | strat_al |
| SciFact evidence | 0.067 | **0.152** | 0.139 | 0.136 | strat_al | strat_al |
| CUAD Non-Compete | 0.150 | 0.284 | 0.240 | **0.294** | lts_yield | lts_yield |
| Jigsaw toxic | 0.712 | 0.734 | 0.747 | **0.759** | lts_yield | lts_yield |
| Civil Comments toxicity | 0.343 | 0.345 | 0.343 | **0.348** | lts_yield | lts |

- Both active samplers beat random on every predicate. Dev-AP LTS wins at ~9% prevalence; `strat_al` is strongest on
  the rare predicates.
- LTS with the gold-free yield reward beats dev-AP LTS almost everywhere and has the best AP on 4 of 5 predicates.
  It loses only on SciFact, where positives do not cluster in embedding space.
- The better teacher (Inkling) mainly helps the rare predicates (threat, SciFact, CUAD); toxic is flat and Civil
  Comments is slightly worse, because the gold label definition is the ceiling there.
- Chung et al.'s proxy-quality gate is weak in this setting and passes less often with the better teacher, so we
  report AP first.

Sources: `results/gemini_teacher/yield_check/summary_at_2000.csv` and
`results/inkling_teacher/compare_vs_gemini/best_arm_by_ap.csv`.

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

Packages (all preinstalled in Colab except `google-genai` and `openai`, which the notebook installs with
`!uv pip install --system`): torch, transformers, scikit-learn, pandas, numpy, pyarrow, matplotlib, google-genai,
openai. The full list is in `pyproject.toml`.

### Run locally with uv

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then from this folder:

```bash
uv sync               # Python 3.12 and all dependencies, pinned in uv.lock
uv run jupyter lab    # open the notebooks
uv run pytest         # pipeline tests
```

For the GPU embedding notebooks in `notebooks/embeddings/`, use `uv sync --group embeddings`. Do not run `uv sync`
on Colab: it would replace Colab's GPU build of PyTorch.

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
├── pyproject.toml, uv.lock         dependencies (see "Run locally with uv")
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

Before the final Track A study we built a larger design: `pipeline/` (a package with checkpoints C0–C7, fault-injection
tests and a synthetic smoke run), `docs/PIPELINE.md`, `notebooks/run_pipeline_colab.ipynb`, and separate embedding
notebooks in `notebooks/embeddings/` with their SciFact outputs in `data/embeddings/scifact/`. On 2026-11-25 the study
was rebuilt as the single notebook above, which recomputes all embeddings in Cell 1 (for SciFact it uses
claim–abstract pair features, not these per-document vectors). Nothing in `results/` comes from these files.

# Architecture

How the Track A study code is organised, what each part does, and the rules that keep the results valid. Every result
in `results/` comes from **`notebooks/project6_study.ipynb`**. The code in `pipeline/` and `docs/PIPELINE.md` is an
earlier, larger design of the same study (see [The earlier pipeline package](#the-earlier-pipeline-package)).

## The study in one picture

```
Cell 1  Hugging Face datasets ──► predicate tables + bge-small embeddings ──► Drive p6/data/
                                                                                   │
Cell 2  definitions only: settings, Teacher, splits, student, samplers, loop, evaluation
                                                                                   │
Cell 3  teacher pilot:  Teacher labels the eval sample ──► teacher quality ──► results/pilot.csv
                                                                                   │
Cell 4  for predicate × arm × seed:                                                │
          run_trajectory ──► 2,000 teacher labels, a proxy snapshot at each budget │
          evaluate        ──► F1 / AP vs gold, gate ──────────────────────────► results/results.csv
                                                                                   │
Cell 5  tables + figures ─────────────────────────────────────────────────────► results/tables/, figures/
Cells 6–9  extra runs (LTS yield reward, other teachers, Inkling rerun), same code
```

All state lives in a Google Drive folder, `MyDrive/p6/` (`ROOT` in Cell 2): `data/` for the inputs, `labels*.sqlite`
for the teacher label caches, and `results*/` for the outputs.

## Components

All of these are defined in Cell 2 unless noted.

| Component | Code | What it does |
|---|---|---|
| Data build | Cell 1: `prep_jigsaw`, `prep_civil`, `prep_cuad`, `prep_scifact`, `save` | Downloads the four datasets, builds one table per dataset (`id`, `text`, gold columns, `group`, `test`) and embeds the text with bge-small-en-v1.5. Writes `data/<table>.parquet` and `data/<table>.npy` (fp16). |
| Predicates | `PREDICATES` | Maps a predicate name (`jigsaw/threat`) to its table, gold column and the natural-language text the teacher is asked about. |
| Splits | `make_splits` | Fixed 20% **test** split (by group, so a contract or claim never spans train and test); a small positive-enriched gold **dev** set (only the LTS reward uses it); the **pool** the samplers pick from; an enriched **eval** sample of test that the teacher labels once. |
| Teacher | `Teacher` | Sends a row and the predicate to an LLM and parses yes/no. Caches every answer in SQLite, keeps a spend ledger from token counts, and enforces the hard `USD_CAP`. |
| Student (proxy) | `fit`, `proba` | Logistic regression with balanced class weights on the frozen embeddings. The same for every arm. |
| Samplers (arms) | `select_random`, `select_strat_al`, `select_lts` + `lts_update`, registered in `SELECT` | Choose which pool rows the teacher labels next. |
| Trajectory loop | `run_trajectory` | One (predicate, arm, seed) run: label the shared seed batch, then repeat select → label → retrain until the largest budget. Saves a proxy snapshot at each budget. |
| Evaluation | `evaluate`, `teacher_quality` | Grades each snapshot against gold on the test split (F1, precision, recall, AP, positives found, Chung's gate). Scores the teacher itself on the eval sample. |
| Driver | Cell 4 | Loops over predicates, arms and seeds, skips finished trajectories, appends rows to `results.csv`, backs up the label cache. |
| Reporting | Cell 5 | Turns `results.csv` into the summary tables and figures. |

## One trajectory, step by step

1. **Shared start.** The seed batch of `SEED_BATCH` (100) random pool rows depends only on the seed, so every arm
   starts from the same labelled rows (a paired design).
2. **Select.** `SELECT[arm](st, BATCH)` returns `BATCH` (50) pool positions. It sees the pool embeddings, the
   teacher labels so far and the current proxy, and nothing else.
3. **Label.** `Teacher.label` returns cached labels for free and calls the API for the rest. An unusable reply is
   cached as `-1` and used as "no".
4. **Retrain.** The proxy is refit on all labels collected so far.
5. **Snapshot.** When the label count reaches a value in `BUDGETS` (250, 500, 1,000, 2,000), the proxy is saved. Smaller
   budgets are prefixes of the same trajectory.
6. **LTS update.** For LTS arms, `lts_update` rewards the cluster that was pulled.

## Rules the code relies on

Breaking one of these silently invalidates results, so check them when you change anything.

- **Samplers never see pool gold labels.** `run_trajectory` passes only embeddings, teacher labels and the model.
  Gold is read in `evaluate`, `teacher_quality` and the LTS dev set only.
- **The test split is never labelled for training.** The pool is built from non-test rows, and the dev set is
  removed from the pool.
- **Splits are deterministic.** `make_splits` uses a fixed seed (13), and the test split comes from Cell 1.
  Changing either changes every number.
- **One teacher label per row.** The cache key is `predicate|model|row_id`, so every arm and seed gets the same
  answer for a row. A rerun with the cache in place costs nothing.
- **The prompt is not in the cache key.** Changing `PROMPT`, a predicate's text or `MAX_CHARS` while keeping the same
  cache returns the old answers. Use a new cache file (or a new model name) for a new prompt.
- **Spend is capped before a call, not after.** `Teacher._call` reserves the worst-case cost of a call and refuses
  to send it if that could cross `USD_CAP`.
- **The teacher model is pinned.** A resumed run reuses the model already in the cache, and the client stops if the
  provider serves a different model version.

## Outputs

| File | Written by | Contents |
|---|---|---|
| `labels.sqlite`, `labels_inkling.sqlite` | `Teacher` | One row per (predicate, model, row): label, raw reply, input and output tokens, timestamp |
| `results/pilot.csv` | Cell 3 | Teacher quality per predicate (kappa, TPR, FPR, precision at prevalence, teacher F1) |
| `results/results.csv` | Cell 4 | One row per (predicate, arm, seed, budget); columns listed in the README |
| `results/gold_ceiling.csv` | Cell 4 | The same proxy trained on all pool gold labels, per predicate |
| `results/tables/`, `results/figures/` | Cell 5 | Summary tables and figures |

In this repository these live under `results/gemini_teacher/`, `results/inkling_teacher/` and `results/label_cache/`.

## The earlier pipeline package

`pipeline/p6/` is the first design of the same study, kept with its tests. It splits the code into modules (config,
data, splits, cluster, teacher, samplers, loop, evaluate) and adds automatic checkpoints (C0–C7) that stop a run when
something looks wrong. `docs/PIPELINE.md` documents it in full. It did not produce the results, but it is the better
starting point if the study code is ever turned into a package: its samplers share one interface
(`reset` / `select` / `observe`), and a sampler receives a `PoolView` object that has no gold field at all.

# Contributing

Thanks for helping with the project. This page covers how the repository is organised, how to set up, and the rules
that keep the published results trustworthy.

## Where things live

| Branch | Contents |
|---|---|
| `main` | The project README and license |
| `Track-A` | Track A, real LLM teacher: study notebook, results, label caches |
| `track-b` | Track B, gold-label oracle study |

Start from the branch for the track you are working on and open a pull request back into it. Do not push straight
to `main` or to a track branch.

## Set up

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then from the repository folder:

```bash
uv sync               # Python 3.12 and all dependencies, pinned in uv.lock
uv run jupyter lab    # open the notebooks
uv run pytest         # pipeline tests
```

The full study runs in Google Colab on a T4 GPU, with its data in Google Drive. See the README for the steps.

To understand or change the study code, read:

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how the study code fits together and the rules it relies on
- [docs/EXTENDING.md](docs/EXTENDING.md): how to add a sampler, predicate or teacher

## Rules

**Results**

- Never edit a file in `results/` by hand. Every number in it must come from the notebook.
- New runs go to a new folder (for example `results_<name>/`). Do not append to or overwrite the published results.
- Keep the printed outputs in `notebooks/project6_study.ipynb`. They are the record of the published run, so do not
  clear them or rerun its cells in place.
- Do not change the splits, seeds or budgets of the published study. If an experiment needs different ones, make it a
  new run in a new folder and say so in the pull request.

**Secrets and large files**

- Never commit API keys. In Colab use the Secrets panel (`BIG_DATA` for Gemini, `OPENROUTER` for OpenRouter); locally
  use environment variables or an `.env` file, which git ignores.
- Do not commit parquet files or full-size embeddings. `.gitignore` already excludes them; `data/README.md` says where
  they come from.

**Dependencies**

- Add packages with `uv add <package>` (or `uv add --group notebooks <package>`) and commit `pyproject.toml` and
  `uv.lock` together.
- Notebooks that run in Colab install only what Colab lacks, with `!uv pip install --system <package>`.

**Paid API calls**

- Before a run that calls an LLM, estimate the cost (rows not yet in the cache × cost per call) and set `USD_CAP`
  to match. Put the estimate and the actual spend in the pull request.
- Commit the updated label cache with the results it produced, so the run can be repeated for free.

## Pull requests

- Keep one change per pull request: a new sampler, a new predicate, a fix.
- Run `uv run pytest` if you touched `pipeline/`.
- In the description, say what changed, what you ran, where the new results are, and what it cost.
- If a change affects any reported number, say which numbers and why.

# Adding a sampler, predicate or teacher

All three changes go in `notebooks/project6_study.ipynb`, mostly in Cell 2. Read [ARCHITECTURE.md](ARCHITECTURE.md)
first, especially "Rules the code relies on".

Two things apply to every change:

- **Write new results to a new folder.** Set `OUT` to a new path (for example `f"{ROOT}/results_greedy"`) before
  running, so the published results are never mixed with new ones. Cells 8–9 do this for the Inkling rerun.
- **Check the cost before a full run.** Cached labels are free, but every new row the teacher has not seen is a paid
  call. The ledger stops the run at `USD_CAP`, so set the cap to what you are willing to spend.

## Add a sampler

A sampler is a function `select_<name>(st, b)` that returns `b` pool positions (indices into the pool, not row ids)
that are not labelled yet. `st` holds everything the sampler may use:

| Key | Meaning |
|---|---|
| `st["X"]` | Pool embeddings (fp32, one row per pool row) |
| `st["labels"]` | Teacher labels so far: `1`, `0`, or `-1` for unlabelled |
| `st["unlab"]()` | Positions of the unlabelled rows |
| `st["model"]` | The proxy trained on all labels so far (`None` until both classes have been seen) |
| `st["rng"]` | A random generator seeded by (seed, arm), so runs are repeatable |

The sampler must not read gold labels. `st` does not contain them, so do not reach for the global data dict either.

**1. Write the function in Cell 2**, next to the other samplers. Example: greedy relevance feedback (Track B's S2),
which takes the rows the current proxy scores highest:

```python
def select_greedy(st, b):
    """Greedy relevance feedback: the b unlabelled rows the current proxy scores highest."""
    u = st["unlab"]()
    if st["model"] is None:                            # no proxy yet: fall back to random
        return st["rng"].choice(u, b, replace=False)
    p = proba(st["model"], st["X"])[u]
    return u[np.argsort(-p, kind="stable")[:b]]
```

**2. Register it.** Add it to `SELECT` and choose where it runs:

```python
SELECT["greedy"] = select_greedy
ARMS = ("random", "strat_al", "lts", "greedy")         # on every predicate
# or, to try it on one predicate first:
ABLATIONS = {"jigsaw/threat": ("lts_yield", "lts_k20", "greedy")}
```

**3. If it keeps state between rounds** (like LTS's win and loss counts), set the state up in `run_trajectory` where
the `arm.startswith("lts")` block does, and update it after each batch the way `lts_update` is called.

**4. Give it a plot style.** Cell 5 draws only arms that have an entry in `STYLE` and, for the main figures, are listed
in `MAIN`:

```python
STYLE["greedy"] = dict(color="#7b5cd6", marker="P", ls="-", label="Greedy relevance feedback")
MAIN = ["random", "strat_al", "lts", "greedy"]
```

**5. Run Cell 4.** It skips every (predicate, arm, seed) already in `results.csv`, so only the new arm runs.

## Add a predicate

A predicate is a yes/no question over one text column. It needs a table with gold labels and embeddings.

**If the dataset is already built** (Jigsaw, Civil Comments, CUAD or SciFact), add one line to `PREDICATES` in Cell 2:

```python
# name: (table, gold column, text the teacher is asked about)
"jigsaw/identity_hate": ("jigsaw", "gold_identity_hate",
                         "The comment attacks or demeans people based on an identity such as race, religion, "
                         "gender, or sexual orientation."),
```

The gold column must exist in the table. For this example, add it in `prep_jigsaw` in Cell 1
(`"gold_identity_hate": df["identity_hate"].astype(np.int8)`), then rebuild the Jigsaw table: delete
`data/jigsaw.parquet` and `data/jigsaw.npy` on Drive and rerun Cell 1, which skips the datasets that are already
built.

**If it is a new dataset**, add a `prep_<name>()` function to Cell 1. It returns a DataFrame with these columns:

| Column | Meaning |
|---|---|
| `id` | A stable, unique string id per row. The label cache is keyed on it, so it must not change between builds. |
| `text` | The text the teacher reads and the encoder embeds |
| `gold` (or `gold_<name>`) | 0/1 gold label |
| `group` | Rows that must stay on the same side of the test split (a document, a claim). Use `id` if rows are independent. |

Add `("<name>", prep_<name>)` to the build loop and `("<name>", ["gold"])` to the summary loop at the end of Cell 1;
`save` then embeds the text and writes the parquet and `.npy` files. Pin the dataset revision if the source offers
one.

**Check the prevalence.** Cell 1's summary prints the positive count in the test split. A predicate with only a
handful of test positives gives very noisy F1 and AP.

## Add a teacher

A new teacher is a subclass of `Teacher` that changes only how one API call is made. Cell 8's `InklingTeacher` is the
worked example: it calls Inkling Small through OpenRouter and keeps the cache, ledger and spend cap.

**1. Set the module-level settings** the base class reads:

```python
MODEL, PRICE = "my-model", (0.40, 1.60)    # cache-key name; USD per 1M input / output tokens
USD_CAP = 10.0                             # hard cap for this teacher's ledger
OUT = f"{ROOT}/results_my_model"           # new results folder
```

**2. Subclass `Teacher`.** Override `__init__` to open a **new** cache file and create the API client (copy
`InklingTeacher.__init__`), and override `_call(self, prompt)`:

- check and reserve the spend cap exactly as the base `_call` does;
- send the prompt with temperature 0;
- retry on rate limits (429), timeouts and 5xx errors; raise `TeacherDown` on anything else;
- add the call's tokens to `self.spent`;
- return `(label, raw_text, input_tokens, output_tokens)`, where `label` is `1`, `0`, or `-1` for an unusable reply.

`label()`, caching, backups and `usd_per_call()` are inherited and need no change.

**3. Pilot it first.** Label the eval sample with the new teacher and check `teacher_quality` against gold before the
full run, as Cell 3 does. On a rare predicate, look at `precision_at_prevalence`, not only kappa: a teacher with a
small false-positive rate can still be wrong on most of the rows it calls positive.

**Use a new cache file and a distinct `MODEL` name.** The cache key is `predicate|model|row_id` and does not include
the prompt. Reusing a file or a name returns another teacher's (or another prompt's) answers without any error.

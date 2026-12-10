"""Two-level bootstrap for the Chung replication (arm A).

Estimand: proxy_macro_F1 - LLM_macro_F1 on a shared held-out gold set, where the
proxy is trained on a random 1000-row LLM-labelled sample. Two sources of
variability:
  1. TRAINING SEEDS (which random 1000-row sample was drawn), resampled WITH
     replacement;
  2. EVAL ROWS (which ~2000 held-out rows), resampled WITH replacement, SHARED
     across the chosen seeds in a draw.
The LLM side has no seed variability (labelled once, temperature 0), so only the
proxy predictions are reseeded; the LLM predictions are fixed per eval row.

With only 5 training seeds the seed component is coarse — report that caveat.
"""
from __future__ import annotations

import numpy as np

from .metrics import macro_f1


def chung_two_level_bootstrap(eval_gold, eval_llm, proxy_pred_by_seed,
                              *, n_boot=2000, seed=0):
    """eval_gold, eval_llm: arrays over the N eval rows (ints).
    proxy_pred_by_seed: {seed -> array over the N eval rows} of proxy predictions.
    Returns dict with observed mean diff, 95% CI, and bookkeeping.
    """
    eval_gold = np.asarray(eval_gold).astype(int)
    eval_llm = np.asarray(eval_llm).astype(int)
    seeds = sorted(proxy_pred_by_seed)
    N = len(eval_gold)
    if not seeds or N == 0:
        return {"observed_diff": None, "ci95_lo": None, "ci95_hi": None,
                "n_boot_used": 0, "n_seeds": len(seeds)}
    # observed: mean over ALL seeds of (proxy - LLM) macro-F1 on the full eval set
    obs = float(np.mean([macro_f1(eval_gold, proxy_pred_by_seed[s])
                         - macro_f1(eval_gold, eval_llm) for s in seeds]))
    rng = np.random.default_rng(seed)
    n_seeds = len(seeds)
    diffs = []
    for _ in range(n_boot):
        # (1) resample TRAINING SEEDS with replacement
        pick_seeds = [seeds[i] for i in rng.integers(0, n_seeds, size=n_seeds)]
        # (2) resample EVAL ROWS with replacement, SHARED across those seeds
        ridx = rng.integers(0, N, size=N)
        eg = eval_gold[ridx]; el = eval_llm[ridx]
        if len(set(eg.tolist())) < 2:
            continue                    # macro-F1 undefined on a one-class resample
        llm_f1 = macro_f1(eg, el)
        per_seed = [macro_f1(eg, proxy_pred_by_seed[s][ridx]) - llm_f1 for s in pick_seeds]
        diffs.append(float(np.mean(per_seed)))
    diffs = np.array(diffs)
    lo = float(np.percentile(diffs, 2.5)) if diffs.size else None
    hi = float(np.percentile(diffs, 97.5)) if diffs.size else None
    return {"observed_diff": obs, "ci95_lo": lo, "ci95_hi": hi,
            "n_boot": int(n_boot), "n_boot_used": int(diffs.size),
            "n_seeds": n_seeds,
            "bootstrap": "two-level: training seeds (with replacement) x eval rows "
                         "(with replacement, shared across chosen seeds)",
            "caveat": "only %d training seeds -> coarse seed component" % n_seeds}

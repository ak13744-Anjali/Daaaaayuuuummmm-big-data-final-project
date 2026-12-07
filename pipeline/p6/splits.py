"""Step 3: frozen splits.

  test      20%, stratified (grouped by contract/claim where needed). Gold used only for final evaluation.
  dev       enriched gold set (~150 pos / 850 neg, whole groups). Used for: teacher pilot (subset), LTS reward
            validation, gate calibration. Its rows are removed from the pool.
  pool      the haystack. Arms see embeddings + teacher labels only, never pool gold.
  test_llm  enriched subsample of test, labelled once by the teacher -> F1_LLM for Chung's gate.
  pilot     subset of dev for the teacher pilot (C5).
Enriched sets carry importance weights that restore population prevalence for every metric computed on them.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, train_test_split


@dataclass
class Splits:
    test: np.ndarray
    dev: np.ndarray
    pool: np.ndarray
    test_llm: np.ndarray
    pilot: np.ndarray
    prevalence: float           # population prevalence used for importance weights
    dropped: np.ndarray         # rows of dev groups trimmed away to keep dev small (never used anywhere)

    def as_dict(self):
        return {k: getattr(self, k) for k in ("test", "dev", "pool", "test_llm", "pilot", "dropped")}


def id_hash(ids) -> str:
    return hashlib.sha256("\n".join(sorted(map(str, ids))).encode()).hexdigest()[:16]


def enrich_weights(y_sample: np.ndarray, prevalence: float) -> np.ndarray:
    """Weights so that a positive-enriched sample behaves like the population for weighted metrics."""
    ps = y_sample.mean()
    if ps in (0.0, 1.0):
        return np.ones(len(y_sample))
    return np.where(y_sample == 1, prevalence / ps, (1 - prevalence) / (1 - ps))


def _stratified_take(idx, y, n_pos, n_neg, rng):
    pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
    take = np.concatenate([rng.choice(pos, min(n_pos, len(pos)), replace=False),
                           rng.choice(neg, min(n_neg, len(neg)), replace=False)])
    return np.sort(take)


def make_splits(gold: np.ndarray, groups: np.ndarray, cfg, grouped: bool, fixed_test_mask=None) -> Splits:
    rng = np.random.default_rng(cfg.split_seed)
    n = len(gold)
    all_idx = np.arange(n)
    prevalence = float(gold.mean())

    # ---- test
    if fixed_test_mask is not None:                       # SciFact: claims_dev pairs
        test = all_idx[fixed_test_mask]
    elif grouped:
        k = int(round(1 / cfg.test_frac))
        sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=cfg.split_seed)
        _, test = next(sgkf.split(all_idx, gold, groups))
    else:
        _, test = train_test_split(all_idx, test_size=cfg.test_frac, stratify=gold,
                                   random_state=cfg.split_seed)
    test = np.sort(test)
    rest = np.setdiff1d(all_idx, test)

    # ---- dev: whole groups, enriched with positives, positives capped at 25% of the remaining positives
    g_rest = groups[rest]
    uniq, inv = np.unique(g_rest, return_inverse=True)
    g_pos = np.bincount(inv, weights=gold[rest]).astype(int)
    order = rng.permutation(len(uniq))
    pos_groups = [g for g in order if g_pos[g] > 0]
    neg_groups = [g for g in order if g_pos[g] == 0]
    pos_target = min(cfg.dev_pos, int(0.25 * gold[rest].sum()))
    chosen, npos = [], 0
    for g in pos_groups:
        if npos >= pos_target:
            break
        chosen.append(g)
        npos += g_pos[g]
    chosen_set = set(chosen)
    dev_mask = np.isin(inv, list(chosen_set))
    nneg = int((gold[rest][dev_mask] == 0).sum())
    extra = []
    for g in neg_groups:
        if nneg >= cfg.dev_neg:
            break
        extra.append(g)
        nneg += int((inv == g).sum())
    dev_mask |= np.isin(inv, extra)
    dev_full = rest[dev_mask]
    # trim surplus negatives (rows stay out of the pool so groups remain disjoint)
    dpos, dneg = dev_full[gold[dev_full] == 1], dev_full[gold[dev_full] == 0]
    keep_neg = rng.choice(dneg, min(cfg.dev_neg, len(dneg)), replace=False) if len(dneg) else dneg
    dev = np.sort(np.concatenate([dpos, keep_neg]))
    dropped = np.setdiff1d(dev_full, dev)
    pool = np.setdiff1d(rest, dev_full)

    pilot = _stratified_take(dev, gold, cfg.pilot_pos, cfg.pilot_neg, rng)
    test_llm = _stratified_take(test, gold, cfg.test_llm_pos, cfg.test_llm_neg, rng)
    return Splits(test, dev, pool, test_llm, pilot, prevalence, dropped)

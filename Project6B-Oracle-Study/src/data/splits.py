"""Deterministic, leakage-safe splitting + split fingerprinting.

Two modes:
  - make_splits: train/val/test (kept for the synthetic fixture & legacy tests).
  - make_pool_test_split: PROTOCOL split — one fixed ~65% acquisition pool /
    ~35% held-out test, stratified after dedup (Part B).

Splits are fully determined by `seed`, computed on *ids*, stratified by label.
`split_fingerprint` hashes the sorted id-sets so a run records exactly which
split it used (reproducibility).
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd


def _stratified_id_partition(df, seed, fracs, label_col, id_col):
    """Return a list of id-arrays, one per fraction, stratified by label.

    `fracs` are the fractions for all but the last partition; the remainder goes
    to the last partition.
    """
    rng = np.random.default_rng(seed)
    n_parts = len(fracs) + 1
    buckets = [[] for _ in range(n_parts)]
    for _, group in df.groupby(label_col, sort=True):
        ids = group[id_col].to_numpy()
        ids = ids[rng.permutation(len(ids))]
        n = len(ids)
        cuts = []
        acc = 0
        for f in fracs:
            k = int(round(n * f))
            cuts.append((acc, acc + k))
            acc += k
        cuts.append((acc, n))
        for b, (lo, hi) in enumerate(cuts):
            buckets[b].append(ids[lo:hi])
    return [np.concatenate(b) if b else np.array([], dtype=df[id_col].dtype) for b in buckets]


def _subset(df, ids, id_col):
    return df[df[id_col].isin(set(ids.tolist()))].reset_index(drop=True)


def make_splits(
    df: pd.DataFrame,
    *,
    seed: int,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    label_col: str = "label",
    id_col: str = "id",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """train/val/test, disjoint and stratified. Deterministic given `seed`."""
    if not (0 < val_frac < 1 and 0 < test_frac < 1 and val_frac + test_frac < 1):
        raise ValueError("val_frac and test_frac must be in (0,1) and sum to < 1")
    # order: test, val, train(remainder)
    test_ids, val_ids, train_ids = _stratified_id_partition(
        df, seed, [test_frac, val_frac], label_col, id_col
    )
    return (
        _subset(df, train_ids, id_col),
        _subset(df, val_ids, id_col),
        _subset(df, test_ids, id_col),
    )


def make_pool_test_split(
    df: pd.DataFrame,
    *,
    seed: int,
    test_frac: float = 0.35,
    label_col: str = "label",
    id_col: str = "id",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """PROTOCOL split: (acquisition_pool, test). Stratified, deterministic."""
    if not (0 < test_frac < 1):
        raise ValueError("test_frac must be in (0,1)")
    test_ids, pool_ids = _stratified_id_partition(
        df, seed, [test_frac], label_col, id_col
    )
    return _subset(df, pool_ids, id_col), _subset(df, test_ids, id_col)


def split_fingerprint(*frames: pd.DataFrame, id_col: str = "id") -> str:
    """Stable hash of the (sorted) id-sets of each split, for reproducibility."""
    h = hashlib.sha256()
    for frame in frames:
        ids = sorted(frame[id_col].astype(str).tolist())
        h.update(b"\x1f")
        for i in ids:
            h.update(i.encode("utf-8"))
            h.update(b"\x00")
    return h.hexdigest()[:16]

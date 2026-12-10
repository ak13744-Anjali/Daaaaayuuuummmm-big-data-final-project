"""Exact-duplicate detection on text, incl. conflicting-label duplicates.

Step 2 adds detection of duplicate text with CONFLICTING labels and a documented
deterministic resolution policy. Near-duplicate (embedding-NN) detection is still
deferred to the embedding stage.

Deterministic conflict policy (documented, DECISION_LOG D-014):
  For a set of rows sharing identical normalised text but disagreeing on the
  binary label, collapse to ONE row with label = max(labels) (i.e. positive wins
  — "if any annotator-equivalent copy is positive, treat as positive"). This is
  a conservative choice for a rare-positive filter: it avoids discarding scarce
  positive signal. The kept row's id is the lexicographically smallest id among
  the group (stable/deterministic).
"""
from __future__ import annotations

import hashlib

import pandas as pd


def _norm(s) -> str:
    return " ".join(str(s).strip().split()).lower()


def _hash(s) -> str:
    return hashlib.sha1(_norm(s).encode("utf-8")).hexdigest()


def find_duplicates(df: pd.DataFrame, text_col: str = "text") -> pd.Series:
    """Boolean Series marking rows whose normalised text repeats (keep first)."""
    hashes = df[text_col].map(_hash)
    return hashes.duplicated(keep="first")


def duplicate_report(
    df: pd.DataFrame, text_col: str = "text", label_col: str = "label"
) -> dict:
    """Summarise exact text duplicates and conflicting-label duplicates."""
    h = df[text_col].map(_hash)
    grp = df.assign(_h=h).groupby("_h")[label_col]
    group_sizes = grp.size()
    n_dup_rows = int((group_sizes[group_sizes > 1] - 1).sum())
    nunique = grp.nunique()
    conflicting_groups = int((nunique > 1).sum())
    conflicting_rows = int(
        df.assign(_h=h)
        .groupby("_h")
        .filter(lambda g: g[label_col].nunique() > 1)
        .shape[0]
    )
    return {
        "n_rows": int(len(df)),
        "n_unique_text": int(group_sizes.shape[0]),
        "n_duplicate_rows": n_dup_rows,
        "n_conflicting_text_groups": conflicting_groups,
        "n_rows_in_conflicting_groups": conflicting_rows,
    }


def resolve_duplicates(
    df: pd.DataFrame,
    *,
    text_col: str = "text",
    label_col: str = "label",
    id_col: str = "id",
    conflict_policy: str = "drop_conflicts",
) -> tuple[pd.DataFrame, dict]:
    """Collapse exact-text duplicates to one row each. Returns (deduped_df, report).

    conflict_policy (Step 3A default, D-019):
      "drop_conflicts": DROP entire text-groups whose members disagree on the
        label (ambiguous ground truth → remove, don't guess). Non-conflicting
        duplicate groups collapse to one row (keep smallest id).
      "positive_wins" (legacy Step 2, D-014): kept for reproducing the Step-2
        pilot; collapses conflicts to label=max.

    Deterministic in both modes (smallest id kept within a group).
    """
    report = duplicate_report(df, text_col, label_col)
    h = df[text_col].map(_hash)
    work = df.assign(_h=h)

    rows = []
    n_conflict_groups_dropped = 0
    n_conflict_rows_dropped = 0
    n_conflict_positives_dropped = 0
    for _, g in work.groupby("_h", sort=True):
        n_unique = g[label_col].nunique()
        if n_unique > 1:  # conflicting-label duplicate group
            if conflict_policy == "drop_conflicts":
                n_conflict_groups_dropped += 1
                n_conflict_rows_dropped += len(g)
                n_conflict_positives_dropped += int((g[label_col] == 1).sum())
                continue  # drop the whole group
            label = int(g[label_col].max())  # positive_wins (legacy)
        else:
            label = int(g[label_col].iloc[0])
        keep_id = sorted(g[id_col].astype(str).tolist())[0]
        base = g[g[id_col].astype(str) == keep_id].iloc[0].copy()
        base[label_col] = label
        rows.append(base)

    out = pd.DataFrame(rows).drop(columns=["_h"]).reset_index(drop=True)
    report["n_rows_after"] = int(len(out))
    report["n_removed"] = int(len(df) - len(out))
    report["conflict_policy"] = conflict_policy
    report["n_conflict_groups_dropped"] = int(n_conflict_groups_dropped)
    report["n_conflict_rows_dropped"] = int(n_conflict_rows_dropped)
    report["n_conflict_positives_dropped"] = int(n_conflict_positives_dropped)
    return out, report


def drop_duplicates(
    df: pd.DataFrame, text_col: str = "text"
) -> tuple[pd.DataFrame, int]:
    """Legacy exact-dup drop (keeps first). Retained for the synthetic fixture.

    Prefer resolve_duplicates for real labeled data (handles label conflicts).
    """
    dup = find_duplicates(df, text_col)
    n_removed = int(dup.sum())
    return df.loc[~dup].reset_index(drop=True), n_removed

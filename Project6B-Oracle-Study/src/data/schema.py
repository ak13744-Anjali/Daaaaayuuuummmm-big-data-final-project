"""Dataset schema, validation, and the DatasetBundle container.

A validated dataset is a pandas DataFrame with at least:
  - an id column (preserved source identifier),
  - a text column (string),
  - a binary label column (int 0/1).

`DatasetBundle` holds disjoint train/val/test frames plus metadata, and enforces
the leakage invariant that the three id-sets do not overlap.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


class SchemaError(ValueError):
    """Raised when a dataset frame violates the required schema."""


@dataclass(frozen=True)
class LabelDistribution:
    n: int
    n_positive: int
    n_negative: int

    @property
    def prevalence(self) -> float:
        return self.n_positive / self.n if self.n else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "n_positive": self.n_positive,
            "n_negative": self.n_negative,
            "prevalence": self.prevalence,
        }


def validate_frame(
    df: pd.DataFrame,
    id_col: str = "id",
    text_col: str = "text",
    label_col: str = "label",
) -> None:
    """Validate schema; raise SchemaError on any violation.

    Checks: required columns present; no missing/empty text; labels strictly
    binary {0,1} with no NaN; ids unique.
    """
    for col in (id_col, text_col, label_col):
        if col not in df.columns:
            raise SchemaError(f"Missing required column: {col!r}")

    # Text: no nulls, no empty/whitespace-only strings.
    text = df[text_col]
    if text.isna().any():
        n = int(text.isna().sum())
        raise SchemaError(f"{n} rows have missing text in {text_col!r}")
    empty = text.astype(str).str.strip().eq("")
    if empty.any():
        raise SchemaError(f"{int(empty.sum())} rows have empty text in {text_col!r}")

    # Labels: binary {0,1}, no NaN.
    labels = df[label_col]
    if labels.isna().any():
        raise SchemaError(f"{int(labels.isna().sum())} rows have missing labels")
    uniq = set(pd.unique(labels))
    if not uniq.issubset({0, 1}):
        raise SchemaError(f"Labels must be binary 0/1; found values {sorted(uniq)}")

    # IDs: unique.
    if df[id_col].duplicated().any():
        n = int(df[id_col].duplicated().sum())
        raise SchemaError(f"{n} duplicate ids in {id_col!r}")


def label_distribution(df: pd.DataFrame, label_col: str = "label") -> LabelDistribution:
    labels = df[label_col].to_numpy()
    n_pos = int((labels == 1).sum())
    return LabelDistribution(n=len(labels), n_positive=n_pos, n_negative=len(labels) - n_pos)


@dataclass
class DatasetBundle:
    """Disjoint train/val/test frames + metadata.

    `train` is the acquisition pool. The runner-owned GoldLabelStore wraps
    `train`'s labels; samplers only ever see an AcquisitionContext (restricted
    interface), never train labels directly.
    """

    name: str
    predicate: str
    train: pd.DataFrame
    test: pd.DataFrame
    val: pd.DataFrame | None = None  # optional: PROTOCOL 65/35 has no val
    id_col: str = "id"
    text_col: str = "text"
    label_col: str = "label"
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        frames = [self.train, self.test]
        if self.val is not None:
            frames.append(self.val)
        for frame in frames:
            validate_frame(frame, self.id_col, self.text_col, self.label_col)
        self._assert_disjoint()

    def _assert_disjoint(self) -> None:
        tr = set(self.train[self.id_col])
        te = set(self.test[self.id_col])
        if tr & te:
            raise SchemaError(f"train/test share {len(tr & te)} ids (leakage)")
        if self.val is not None:
            va = set(self.val[self.id_col])
            if tr & va:
                raise SchemaError(f"train/val share {len(tr & va)} ids (leakage)")
            if va & te:
                raise SchemaError(f"val/test share {len(va & te)} ids (leakage)")

    def distribution(self) -> dict[str, dict[str, Any]]:
        d = {
            "train": label_distribution(self.train, self.label_col).as_dict(),
            "test": label_distribution(self.test, self.label_col).as_dict(),
        }
        if self.val is not None:
            d["val"] = label_distribution(self.val, self.label_col).as_dict()
        return d

    def train_texts(self) -> list[str]:
        return self.train[self.text_col].astype(str).tolist()

    def train_ids(self) -> np.ndarray:
        return self.train[self.id_col].to_numpy()

    def train_labels_private(self) -> np.ndarray:
        """Internal accessor used ONLY by the gold oracle, never by samplers."""
        return self.train[self.label_col].to_numpy()

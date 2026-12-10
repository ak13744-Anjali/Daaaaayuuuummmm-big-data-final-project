"""Dataset loaders.

Step 1.5 implements:
  - load_jigsaw: reads a LOCAL Jigsaw CSV (train.csv) if present; otherwise
    raises JigsawLoaderError with the manual-download blocker (no auto-download,
    no credential bypass).
  - make_synthetic_fixture: a clearly-labeled synthetic, controllable-prevalence
    fixture for smoke tests (never injected into real-data experiments).

Interface stubs (not yet downloading / embedding):
  - CivilCommentsLoader, ToxicConversationsLoader, plan_20newsgroups.

Security: dataset text is untrusted and is only ever read as data (pandas),
never executed, never used to build shell commands or deserialized objects.
"""
from __future__ import annotations

import os as _os
from pathlib import Path

import numpy as np
import pandas as pd

from .schema import DatasetBundle, validate_frame
from .splits import make_splits, make_pool_test_split, split_fingerprint
from .dedup import drop_duplicates, resolve_duplicates
from ..utils.provenance import dataset_fingerprint

JIGSAW_LABELS = (
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
)


class JigsawLoaderError(RuntimeError):
    """Raised when the Jigsaw data is not locally available."""


class JigsawValidationError(ValueError):
    """Raised when the Jigsaw CSV content fails validation."""


def validate_jigsaw_raw(df: pd.DataFrame, target: str) -> dict:
    """Validate the RAW Jigsaw frame BEFORE any coercion.

    Checks (in order, before str/int conversion):
      - required columns present;
      - missing (NaN) comment_text;
      - empty/whitespace-only comment_text;
      - target label values are a subset of {0,1} (no NaN, no -1, no other);
      - duplicate ids.
    Returns a report dict. Raises JigsawValidationError on hard violations
    (missing columns / non-binary labels), but reports (does not raise) on
    missing/empty text and duplicate ids so the caller can clean deterministically.
    """
    expected = {"id", "comment_text", *JIGSAW_LABELS}
    missing_cols = expected - set(df.columns)
    if missing_cols:
        raise JigsawValidationError(
            f"Jigsaw CSV missing expected columns: {sorted(missing_cols)}. "
            f"Found: {sorted(df.columns)}"
        )

    text = df["comment_text"]
    n_missing_text = int(text.isna().sum())
    # empties among non-null entries only (avoid coercing NaN to 'nan')
    nonnull = text.dropna()
    n_empty_text = int((nonnull.astype(str).str.strip() == "").sum())

    lab = df[target]
    if lab.isna().any():
        raise JigsawValidationError(
            f"{int(lab.isna().sum())} NaN values in target label {target!r}"
        )
    bad = set(pd.unique(lab)) - {0, 1}
    if bad:
        # catches -1 (competition exclusion) or any stray value in the train file
        raise JigsawValidationError(
            f"target {target!r} has non-binary values {sorted(bad)} "
            "(e.g. -1 excluded rows must not appear in train.csv)"
        )

    n_dup_ids = int(df["id"].duplicated().sum())
    return {
        "n_rows_raw": int(len(df)),
        "n_missing_text": n_missing_text,
        "n_empty_text": n_empty_text,
        "n_duplicate_ids": n_dup_ids,
        "target": target,
    }


HF_JIGSAW_MIRROR = "tasksource/jigsaw_toxicity"
# Pinned exact HF dataset revision (resolved 2026-11-28 via HfApi; mirror
# last_modified 2023-05-11). Mirror license tag = apache-2.0, but this does NOT
# automatically supersede the original Jigsaw competition terms (Kaggle rules;
# annotations CC0). Provenance caveat recorded in bundle.meta.
HF_JIGSAW_REVISION = "d72c9a21492fe5db98cebb029f4fb0ec20e78e30"


def _jigsaw_blocker_message(path: Path) -> str:
    return (
        f"Jigsaw train CSV not found at {path}.\n"
        "Options:\n"
        "  (a) Use the public HF mirror (authorized redistribution of the ORIGINAL "
        f"challenge train split, verified 159,571 rows): pass source='hf'.\n"
        "  (b) Manual Kaggle download (login + competition-rule acceptance), then "
        "place train.csv at the path above. NOT auto-downloaded; no credential bypass.\n"
        "      https://www.kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge/data\n"
        "NOTE: official competition TEST labels contain -1 (excluded from scoring); "
        "we never train on them. We use the train split only and carve our own split."
    )


def _load_jigsaw_raw(csv_path, source: str) -> "pd.DataFrame":
    """Return the raw Jigsaw train frame from the chosen source.

    source='csv': read local train.csv (Kaggle manual download).
    source='hf' : load the public HF mirror of the ORIGINAL challenge train split.
    """
    if source == "hf":
        from datasets import load_dataset

        ds = load_dataset(HF_JIGSAW_MIRROR, split="train", revision=HF_JIGSAW_REVISION)
        return ds.to_pandas()
    if source == "csv":
        path = Path(csv_path)
        if not path.exists():
            raise JigsawLoaderError(_jigsaw_blocker_message(path))
        return pd.read_csv(path)
    raise ValueError(f"source must be 'csv' or 'hf', got {source!r}")


def load_jigsaw(
    csv_path: str | Path = "data/raw/jigsaw/train.csv",
    *,
    target: str = "threat",
    source: str = "csv",
    split_seed: int = 0,
    test_frac: float = 0.35,
    max_rows: int | None = None,
    conflict_policy: str = "drop_conflicts",
) -> DatasetBundle:
    """Load the Jigsaw train data as a binary bundle for one `target` label.

    `source`: 'csv' (local Kaggle train.csv) or 'hf' (public mirror of the
    ORIGINAL challenge train split).

    PROTOCOL (Step 2): only the train split is used (official competition test
    labels are -1 / unavailable). Validation happens BEFORE coercion; duplicates
    (incl. conflicting-label) are resolved BEFORE splitting; the split is a
    single fixed ~65/35 pool/test, stratified, deterministic in `split_seed`.

    The bundle's `val` is a tiny stratified slice carved from the test ONLY to
    satisfy the DatasetBundle container; the PROTOCOL evaluates on `test` and
    does NOT tune on `val`. (Primary study uses a fixed 0.5 threshold.)
    """
    if target not in JIGSAW_LABELS:
        raise ValueError(f"target must be one of {JIGSAW_LABELS}, got {target!r}")

    df = _load_jigsaw_raw(csv_path, source)

    # 1) VALIDATE raw content before any conversion (null/empty/label/dup-id).
    report = validate_jigsaw_raw(df, target)
    report["source"] = source

    # 2) Clean: drop missing/empty text (report already counted them).
    keep = df["comment_text"].notna() & (
        df["comment_text"].astype(str).str.strip() != ""
    )
    df = df.loc[keep]

    frame = pd.DataFrame(
        {
            "id": df["id"].astype(str),
            "text": df["comment_text"].astype(str),
            "label": df[target].astype(int),  # safe now: validated subset of {0,1}
        }
    )

    # 3) Resolve duplicates BEFORE splitting. Step-3A default: DROP conflicting-
    #    label text-groups (ambiguous ground truth), collapse the rest.
    frame, dup_report = resolve_duplicates(frame, conflict_policy=conflict_policy)
    validate_frame(frame)

    if max_rows is not None and len(frame) > max_rows:
        frame = _stratified_subsample(frame, max_rows, split_seed)

    # 4) Single fixed stratified pool/test split (~65/35). NO separate val:
    #    the PROTOCOL evaluates on test at a fixed 0.5 threshold (no tuning set).
    pool, test = make_pool_test_split(frame, seed=split_seed, test_frac=test_frac)

    fp = split_fingerprint(pool, test)
    manifest = dataset_fingerprint(
        frame["id"].tolist(), frame["text"].tolist(), frame["label"].tolist()
    )

    return DatasetBundle(
        name="jigsaw",
        predicate=f"The comment contains {target.replace('_', ' ')}.",
        train=pool,
        test=test,
        val=None,  # PROTOCOL 65/35: no validation set
        meta={
            "target": target,
            "source": source,
            "source_ref": (HF_JIGSAW_MIRROR if source == "hf" else str(csv_path)),
            "hf_revision": (HF_JIGSAW_REVISION if source == "hf" else None),
            "raw_validation": report,
            "dedup_report": dup_report,
            "dataset_manifest": manifest,
            "split": "fixed pool/test 65/35, stratified, NO val (PROTOCOL)",
            "split_seed": split_seed,
            "test_frac": test_frac,
            "split_fingerprint": fp,
            "oracle": "SIMULATED GOLD-LABEL ORACLE — NOT LLM LABELING",
            "license_caveat": (
                "HF mirror tag apache-2.0 does NOT automatically supersede the "
                "original Jigsaw competition terms (Kaggle rules; annotations CC0)."
            ),
            "note": "train split only; official competition test labels -1/unavailable",
            "limitation": "single fixed split limits generalization claims",
        },
    )


def _stratified_subsample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frac = n / len(df)
    keep = []
    for _, g in df.groupby("label", sort=True):
        k = max(1, int(round(len(g) * frac)))
        idx = rng.permutation(len(g))[:k]
        keep.append(g.iloc[idx])
    out = pd.concat(keep).reset_index(drop=True)
    return out


def make_synthetic_fixture(
    *,
    n: int = 2000,
    prevalence: float = 0.05,
    seed: int = 0,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
) -> DatasetBundle:
    """A clearly-labeled SYNTHETIC fixture for smoke tests only.

    Positives contain a distinctive token so an embedding/BoW proxy can learn
    something; this is a test fixture, never mixed into real experiments.
    """
    rng = np.random.default_rng(seed)
    n_pos = max(1, int(round(n * prevalence)))
    labels = np.zeros(n, dtype=int)
    labels[:n_pos] = 1
    rng.shuffle(labels)

    neg_words = ["weather", "garden", "recipe", "holiday", "music", "river", "coffee"]
    pos_words = ["threatquux", "menaceword", "harmtoken"]
    texts = []
    for y in labels:
        base = rng.choice(neg_words, size=rng.integers(4, 9)).tolist()
        if y == 1:
            base += rng.choice(pos_words, size=rng.integers(1, 3)).tolist()
        texts.append(" ".join(base))

    frame = pd.DataFrame(
        {"id": [f"syn-{i}" for i in range(n)], "text": texts, "label": labels}
    )
    validate_frame(frame)
    train, val, test = make_splits(frame, seed=seed, val_frac=val_frac, test_frac=test_frac)
    return DatasetBundle(
        name="synthetic",
        predicate="SYNTHETIC fixture: text contains a positive marker token.",
        train=train,
        val=val,
        test=test,
        meta={
            "synthetic": True,
            "target_prevalence": prevalence,
            "split_fingerprint": split_fingerprint(train, val, test),
            "oracle": "SIMULATED GOLD-LABEL ORACLE — NOT LLM LABELING",
            "warning": "synthetic test fixture — not a research dataset",
        },
    )


HF_CIVIL = "google/civil_comments"
HF_CIVIL_REVISION = "f2970eb3a55777454c94069077cc8d9b5866312d"  # pinned (CC0-1.0)


def _thin_pool_positives(pool: pd.DataFrame, target_prev: float, seed: int, label_col="label"):
    """Uniformly remove POSITIVES from the pool to reach ~target_prev, keeping
    ALL negatives. Deterministic. Returns (thinned_pool, report)."""
    pos = pool[pool[label_col] == 1]
    neg = pool[pool[label_col] == 0]
    n_neg = len(neg)
    # target_prev = k_pos / (k_pos + n_neg) -> k_pos = target_prev*n_neg/(1-target_prev)
    k_pos = int(round(target_prev * n_neg / (1.0 - target_prev)))
    k_pos = min(k_pos, len(pos))
    rng = np.random.default_rng(seed)
    keep_pos_idx = rng.permutation(len(pos))[:k_pos]
    kept_pos = pos.iloc[sorted(keep_pos_idx)]
    thinned = pd.concat([kept_pos, neg]).sort_values("id").reset_index(drop=True)
    report = {
        "target_prevalence": target_prev,
        "pool_positives_before": int(len(pos)),
        "pool_positives_after": int(k_pos),
        "pool_negatives": int(n_neg),
        "pool_prevalence_after": float(k_pos / (k_pos + n_neg)) if (k_pos + n_neg) else 0.0,
        "thinning_seed": seed,
    }
    return thinned, report


def load_civil_comments(
    *,
    toxicity_threshold: float = 0.5,
    n_subsample: int = 120_000,
    subsample_seed: int = 0,
    split_seed: int = 0,
    test_frac: float = 0.35,
    pool_target_prevalence: float | None = 0.003,
    thinning_seed: int = 0,
) -> DatasetBundle:
    """Civil Comments binary bundle (predicate: toxicity >= threshold).

    Reproducible ~`n_subsample` random subsample; dedup before split; 65/35
    split; POOL thinned to ~`pool_target_prevalence` by uniformly removing
    positives (test stays at NATURAL prevalence). Pinned HF revision; CC0-1.0.
    """
    from datasets import load_dataset

    ds = load_dataset(HF_CIVIL, split="train", revision=HF_CIVIL_REVISION)
    df = ds.to_pandas()  # columns incl. text, toxicity, sub-scores
    # reproducible subsample
    rng = np.random.default_rng(subsample_seed)
    if len(df) > n_subsample:
        idx = rng.permutation(len(df))[:n_subsample]
        df = df.iloc[sorted(idx)].reset_index(drop=True)
    orig_prev = float((df["toxicity"] >= toxicity_threshold).mean())

    frame = pd.DataFrame({
        "id": [f"cc-{i}" for i in range(len(df))],
        "text": df["text"].astype(str),
        "label": (df["toxicity"].astype(float) >= toxicity_threshold).astype(int),
    })
    frame = frame[frame["text"].str.strip() != ""].reset_index(drop=True)
    frame, dup_report = resolve_duplicates(frame, conflict_policy="drop_conflicts")
    validate_frame(frame)

    pool, test = make_pool_test_split(frame, seed=split_seed, test_frac=test_frac)
    thin_report = None
    if pool_target_prevalence is not None:
        pool, thin_report = _thin_pool_positives(pool, pool_target_prevalence, thinning_seed)

    fp = split_fingerprint(pool, test)
    manifest = dataset_fingerprint(frame["id"].tolist(), frame["text"].tolist(), frame["label"].tolist())
    return DatasetBundle(
        name="civil_comments",
        predicate=f"The comment is toxic (toxicity >= {toxicity_threshold}).",
        train=pool, test=test, val=None,
        meta={
            "target": "toxicity_ge_0.5",
            "source": HF_CIVIL, "hf_revision": HF_CIVIL_REVISION, "license": "cc0-1.0",
            "toxicity_threshold": toxicity_threshold,
            "n_subsample": int(len(frame)), "subsample_seed": subsample_seed,
            "original_prevalence_in_subsample": orig_prev,
            "dedup_report": dup_report, "thinning_report": thin_report,
            "split": ("65/35 pool/test; POOL thinned, TEST natural prevalence"
                      if pool_target_prevalence is not None
                      else "65/35 pool/test; NO thinning (natural prevalence pool+test)"),
            "split_seed": split_seed, "test_frac": test_frac,
            "split_fingerprint": fp, "dataset_manifest": manifest,
            "oracle": "SIMULATED GOLD-LABEL ORACLE — NOT LLM LABELING",
            "limitation": "single fixed split; aggregate human toxicity binarised at a threshold",
        },
    )


NG_POSITIVE_SUBCLASSES = (
    "rec.autos", "rec.motorcycles", "rec.sport.baseball", "rec.sport.hockey",
)


def load_20newsgroups(
    *,
    split_seed: int = 0,
    test_frac: float = 0.35,
    pool_target_prevalence: float | None = 0.01,
    thinning_seed: int = 0,
) -> DatasetBundle:
    """20 Newsgroups binary bundle: positive = membership in the 4 rec.* classes.

    Loaded with remove=(headers,footers,quotes); empty records dropped. 65/35
    split; POOL thinned to ~1% positives; test at NATURAL prevalence. The 4
    positive subclasses are kept in ANALYSIS-ONLY metadata (subtype_of_id) for
    subtype-coverage eval; newsgroup names are NEVER exposed as features.
    """
    # macOS python.org installs often lack a system cert bundle; point urllib at
    # certifi so sklearn's download works (first run only; then cached locally).
    try:
        import certifi
        _os.environ.setdefault("SSL_CERT_FILE", certifi.where())
        import ssl as _ssl
        _ssl._create_default_https_context = (
            lambda *a, **k: _ssl.create_default_context(cafile=certifi.where())
        )
    except Exception:
        pass
    from sklearn.datasets import fetch_20newsgroups

    bunch = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"),
                               random_state=split_seed)
    target_names = bunch.target_names
    texts = bunch.data
    targets = bunch.target
    rows = []
    subtype = {}
    for i, (t, y) in enumerate(zip(texts, targets)):
        if t is None or str(t).strip() == "":
            continue
        name = target_names[y]
        rid = f"ng-{i}"
        label = 1 if name in NG_POSITIVE_SUBCLASSES else 0
        rows.append({"id": rid, "text": str(t), "label": label})
        if label == 1:
            subtype[rid] = name  # analysis-only
    frame = pd.DataFrame(rows)
    frame, dup_report = resolve_duplicates(frame, conflict_policy="drop_conflicts")
    validate_frame(frame)

    pool, test = make_pool_test_split(frame, seed=split_seed, test_frac=test_frac)
    thin_report = None
    if pool_target_prevalence is not None:
        pool, thin_report = _thin_pool_positives(pool, pool_target_prevalence, thinning_seed)

    fp = split_fingerprint(pool, test)
    manifest = dataset_fingerprint(frame["id"].tolist(), frame["text"].tolist(), frame["label"].tolist())
    return DatasetBundle(
        name="20newsgroups",
        predicate="The post is about recreation: cars, motorcycles, baseball, or hockey.",
        train=pool, test=test, val=None,
        meta={
            "target": "rec_autos_moto_baseball_hockey",
            "source": "sklearn.datasets.fetch_20newsgroups",
            "preprocessing": "remove=(headers,footers,quotes); drop empty",
            "positive_subclasses": list(NG_POSITIVE_SUBCLASSES),
            "subtype_of_id": subtype,  # ANALYSIS-ONLY; never a sampler feature
            "dedup_report": dup_report, "thinning_report": thin_report,
            "split": "65/35 pool/test; POOL thinned to ~1%, TEST natural prevalence",
            "split_seed": split_seed, "test_frac": test_frac,
            "split_fingerprint": fp, "dataset_manifest": manifest,
            "oracle": "SIMULATED GOLD-LABEL ORACLE — NOT LLM LABELING",
            "limitation": "single fixed split",
        },
    )


# --------------------------------------------------------------------------
# Legacy interface stubs (kept for provenance; superseded by the functions
# above). These do NOT download data; calling .load() raises NotImplementedError.
# --------------------------------------------------------------------------
class CivilCommentsLoader:
    """Interface for google/civil_comments (HuggingFace, CC0).

    Supports a FUTURE fixed-predicate prevalence sweep: fix 'positive =
    toxicity >= theta' for one theta, then vary prevalence ONLY by controlled
    subsampling of the acquisition pool. Changing theta is a SEPARATE
    predicate-difficulty experiment (A2), not a prevalence change.
    """

    HF_NAME = "google/civil_comments"

    def __init__(self, toxicity_threshold: float = 0.5):
        self.toxicity_threshold = toxicity_threshold

    def load(self, **_):
        raise NotImplementedError(
            "CivilCommentsLoader is an interface stub (Step 1.5). Full download "
            "deferred: ~2M rows, needs chunked embedding on 16GB RAM. "
            "Prevalence sweep fixes theta and subsamples the pool; threshold "
            "sweep (A2) varies theta separately."
        )


class ToxicConversationsLoader:
    """Interface for the MTEB Toxic Conversations classification set.

    Relationship to Civil Comments: Toxic Conversations is DERIVED from the
    Civil Comments / Jigsaw-unintended-bias data. We therefore do NOT treat
    results on both as independent cross-dataset generalization.
    """

    MTEB_TASK = "ToxicConversationsClassification"

    def load(self, **_):
        raise NotImplementedError(
            "ToxicConversationsLoader is an interface stub (Step 1.5). Used later "
            "as the Chung-style baseline anchor. Shares source with Civil "
            "Comments — not independent generalization."
        )


def plan_20newsgroups() -> dict:
    """Return the PLAN for a future 20 Newsgroups subtype-diversity benchmark.

    Combine several predefined topic classes into ONE binary positive target so
    the positive class has explicit, distinct subtypes (unlike Jigsaw's
    overlapping labels). Not implemented in Step 1.5.
    """
    return {
        "status": "planned_not_implemented",
        "idea": "one-vs-rest binary target built from distinct 20NG topics",
        "why": "explicit distinct subclasses enable a defensible diversity metric",
        "source": "sklearn.datasets.fetch_20newsgroups",
    }

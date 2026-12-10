"""Dataset: schema validation, dedup, deterministic disjoint splits."""
import numpy as np
import pandas as pd
import pytest

from src.data.schema import SchemaError, validate_frame, label_distribution, DatasetBundle
from src.data.dedup import drop_duplicates, find_duplicates
from src.data.splits import make_splits
from src.data.loaders import make_synthetic_fixture


def _frame(n=100, prev=0.1):
    y = np.zeros(n, dtype=int)
    y[: int(n * prev)] = 1
    return pd.DataFrame(
        {"id": [f"r{i}" for i in range(n)], "text": [f"text number {i}" for i in range(n)], "label": y}
    )


def test_schema_valid_passes():
    validate_frame(_frame())


def test_schema_missing_column():
    df = _frame().drop(columns=["label"])
    with pytest.raises(SchemaError):
        validate_frame(df)


def test_schema_missing_text():
    df = _frame()
    df.loc[0, "text"] = None
    with pytest.raises(SchemaError):
        validate_frame(df)


def test_schema_empty_text():
    df = _frame()
    df.loc[1, "text"] = "   "
    with pytest.raises(SchemaError):
        validate_frame(df)


def test_schema_nonbinary_label():
    df = _frame()
    df.loc[2, "label"] = 2
    with pytest.raises(SchemaError):
        validate_frame(df)


def test_schema_duplicate_ids():
    df = _frame()
    df.loc[3, "id"] = df.loc[4, "id"]
    with pytest.raises(SchemaError):
        validate_frame(df)


def test_label_distribution():
    dist = label_distribution(_frame(100, 0.1))
    assert dist.n == 100
    assert dist.n_positive == 10
    assert dist.prevalence == pytest.approx(0.1)


def test_dedup_removes_exact_text():
    df = _frame(10)
    df.loc[5, "text"] = df.loc[0, "text"]  # exact dup
    deduped, removed = drop_duplicates(df)
    assert removed == 1
    assert find_duplicates(deduped).sum() == 0


def test_splits_deterministic_and_disjoint():
    df = _frame(200, 0.1)
    a = make_splits(df, seed=7)
    b = make_splits(df, seed=7)
    for x, y in zip(a, b):
        assert list(x["id"]) == list(y["id"])  # deterministic
    train, val, test = a
    ids_tr, ids_va, ids_te = set(train["id"]), set(val["id"]), set(test["id"])
    assert not (ids_tr & ids_va)
    assert not (ids_tr & ids_te)
    assert not (ids_va & ids_te)
    assert len(ids_tr) + len(ids_va) + len(ids_te) == 200


def test_splits_stratified_keeps_positives_everywhere():
    df = _frame(300, 0.1)
    train, val, test = make_splits(df, seed=1)
    for part in (train, val, test):
        assert part["label"].sum() >= 1  # positives present in each split


def test_bundle_rejects_leakage():
    df = _frame(60, 0.2)
    train, val, test = make_splits(df, seed=0)
    # Force overlap: inject a train id into test.
    bad_test = pd.concat([test, train.iloc[[0]]]).reset_index(drop=True)
    with pytest.raises(SchemaError):
        DatasetBundle("x", "p", train=train, val=val, test=bad_test)


def test_synthetic_fixture_builds_and_reports_prevalence():
    b = make_synthetic_fixture(n=1000, prevalence=0.05, seed=0)
    assert b.meta["synthetic"] is True
    d = b.distribution()
    # overall prevalence should be near target 5%
    total = d["train"]["n"] + d["val"]["n"] + d["test"]["n"]
    pos = d["train"]["n_positive"] + d["val"]["n_positive"] + d["test"]["n_positive"]
    assert 0.03 <= pos / total <= 0.07


# ---- A2: conflicting-label dedup + Jigsaw raw validation + protocol split ----
from src.data.dedup import resolve_duplicates, duplicate_report
from src.data.loaders import validate_jigsaw_raw, JigsawValidationError
from src.data.splits import make_pool_test_split, split_fingerprint


def test_resolve_duplicates_drop_conflicts_default():
    df = pd.DataFrame(
        {
            "id": ["b", "a", "c"],           # 'a','b' share text, conflicting label
            "text": ["same text", "same text", "unique"],
            "label": [0, 1, 0],
        }
    )
    out, rep = resolve_duplicates(df)  # default = drop_conflicts (Step 3A)
    assert rep["n_conflicting_text_groups"] == 1
    assert rep["n_conflict_groups_dropped"] == 1
    assert rep["n_conflict_rows_dropped"] == 2
    assert rep["n_conflict_positives_dropped"] == 1
    # conflicting group dropped entirely; only the unique row remains
    assert len(out) == 1
    assert out.iloc[0]["text"] == "unique"


def test_resolve_duplicates_positive_wins_legacy():
    df = pd.DataFrame(
        {
            "id": ["b", "a", "c"],
            "text": ["same text", "same text", "unique"],
            "label": [0, 1, 0],
        }
    )
    out, rep = resolve_duplicates(df, conflict_policy="positive_wins")
    assert len(out) == 2
    row = out[out["text"] == "same text"].iloc[0]
    assert row["label"] == 1            # positive wins
    assert row["id"] == "a"             # smallest id kept


def test_duplicate_report_counts():
    df = pd.DataFrame(
        {"id": list("abcd"), "text": ["x", "x", "y", "z"], "label": [0, 0, 1, 0]}
    )
    rep = duplicate_report(df)
    assert rep["n_duplicate_rows"] == 1
    assert rep["n_conflicting_text_groups"] == 0


def test_jigsaw_raw_validation_detects_minus_one():
    df = pd.DataFrame(
        {
            "id": ["1", "2"],
            "comment_text": ["hi", "there"],
            "toxic": [0, 1], "severe_toxic": [0, 0], "obscene": [0, 0],
            "threat": [0, -1],  # competition exclusion value
            "insult": [0, 0], "identity_hate": [0, 0],
        }
    )
    with pytest.raises(JigsawValidationError):
        validate_jigsaw_raw(df, "threat")


def test_jigsaw_raw_validation_reports_missing_text():
    df = pd.DataFrame(
        {
            "id": ["1", "2", "3"],
            "comment_text": ["hi", None, "  "],
            "toxic": [0, 0, 0], "severe_toxic": [0, 0, 0], "obscene": [0, 0, 0],
            "threat": [0, 1, 0], "insult": [0, 0, 0], "identity_hate": [0, 0, 0],
        }
    )
    rep = validate_jigsaw_raw(df, "threat")
    assert rep["n_missing_text"] == 1
    assert rep["n_empty_text"] == 1


def test_pool_test_split_deterministic_disjoint_stratified():
    df = _frame(400, 0.1)
    p1, t1 = make_pool_test_split(df, seed=3, test_frac=0.35)
    p2, t2 = make_pool_test_split(df, seed=3, test_frac=0.35)
    assert list(p1["id"]) == list(p2["id"]) and list(t1["id"]) == list(t2["id"])
    assert not (set(p1["id"]) & set(t1["id"]))
    assert abs(len(t1) / 400 - 0.35) < 0.03
    assert p1["label"].sum() >= 1 and t1["label"].sum() >= 1  # stratified


def test_split_fingerprint_stable_and_order_independent():
    df = _frame(100, 0.1)
    p, t = make_pool_test_split(df, seed=0)
    fp1 = split_fingerprint(p, t)
    fp2 = split_fingerprint(p.sample(frac=1, random_state=1), t)  # reorder rows
    assert fp1 == fp2  # depends on id-set, not row order

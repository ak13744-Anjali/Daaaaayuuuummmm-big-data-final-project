"""End-to-end runner, result serialization, no-test-leakage, cache identity."""
import json

import numpy as np
import pytest

from src.data.loaders import make_synthetic_fixture
from src.experiment.runner import run_random_baseline, save_result
from src.embeddings.embedder import text_fingerprint, EmbeddingCache


def test_runner_end_to_end_synthetic(tmp_path):
    bundle = make_synthetic_fixture(n=1500, prevalence=0.1, seed=12345)
    res = run_random_baseline(bundle, budget=200, seed=0, feature_backend="hashing")
    assert res["oracle"].startswith("SIMULATED GOLD-LABEL ORACLE")
    assert res["status"] in ("ok", "ok_after_retry", "single_class_failure")
    if res["status"] != "single_class_failure":
        m = res["test_metrics"]
        assert 0.0 <= m["average_precision"] <= 1.0 or np.isnan(m["average_precision"])
        assert "timings" in res and res["timings"]["total_wall_clock_s"] >= 0
    path = save_result(res, tmp_path)
    assert path.exists()
    # Round-trips as JSON.
    loaded = json.loads(path.read_text())
    assert loaded["method"] == "random"


def test_runner_reproducible(tmp_path):
    bundle = make_synthetic_fixture(n=1500, prevalence=0.1, seed=12345)
    r1 = run_random_baseline(bundle, budget=150, seed=3, feature_backend="hashing")
    r2 = run_random_baseline(bundle, budget=150, seed=3, feature_backend="hashing")
    assert r1["acquisition"]["positives_found"] == r2["acquisition"]["positives_found"]
    if r1["status"] != "single_class_failure" and r2["status"] != "single_class_failure":
        assert r1["test_metrics"]["f1"] == pytest.approx(r2["test_metrics"]["f1"])


def test_runner_test_labels_not_used_in_training():
    """Corrupt TEST labels after splitting; training/acquisition must be
    unaffected (proven by identical acquisition + train stats)."""
    bundle = make_synthetic_fixture(n=1500, prevalence=0.1, seed=12345)
    res_before = run_random_baseline(bundle, budget=200, seed=1, feature_backend="hashing")

    # Flip every test label — if test leaked into train/acq, results would move.
    bundle.test["label"] = 1 - bundle.test["label"]
    res_after = run_random_baseline(bundle, budget=200, seed=1, feature_backend="hashing")

    assert (
        res_before["acquisition"]["positives_found"]
        == res_after["acquisition"]["positives_found"]
    )
    assert res_before["proxy_train"] == res_after["proxy_train"]


def _fp(texts, **kw):
    base = dict(
        model_id="m", revision="r", tokenizer_revision="r",
        pooling="cls", max_length=256, normalize=True,
    )
    base.update(kw)
    return text_fingerprint(texts, **base)


def test_cache_fingerprint_identity_and_invalidation():
    texts = ["a", "b", "c"]
    assert _fp(texts) == _fp(texts)  # identity
    # Any component change invalidates:
    assert _fp(texts) != _fp(texts, model_id="m2")
    assert _fp(texts) != _fp(texts, revision="r2")
    assert _fp(texts) != _fp(texts, tokenizer_revision="r2")
    assert _fp(texts) != _fp(texts, pooling="mean")
    assert _fp(texts) != _fp(texts, max_length=128)
    assert _fp(texts) != _fp(texts, normalize=False)
    assert _fp(texts) != _fp(["a", "b", "d"])


def test_cache_roundtrip(tmp_path):
    cache = EmbeddingCache(tmp_path)
    fp = "deadbeef"
    emb = np.arange(12, dtype=np.float32).reshape(3, 4)
    assert cache.get(fp) is None
    cache.put(fp, emb, {"model": "x"})
    got = cache.get(fp)
    assert got is not None and np.allclose(got, emb)

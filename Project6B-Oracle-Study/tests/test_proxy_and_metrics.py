"""Proxy training (incl. single-class/zero-class failures) + metric correctness."""
import numpy as np
import pytest

from src.models.proxy import LogisticRegressionProxy, SingleClassError
from src.models.features import HashingFeatures
from src.evaluation.metrics import evaluate_predictions, acquisition_efficiency


def test_proxy_trains_with_two_classes():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 8))
    y = np.array([0, 1] * 30)
    X[y == 1] += 2.0  # make classes separable
    proxy = LogisticRegressionProxy(seed=0)
    res = proxy.fit(X, y)
    assert res.status in ("ok", "ok_after_retry")
    assert proxy.is_trained
    proba = proxy.predict_proba_positive(X)
    assert proba.shape == (60,)
    assert np.all((proba >= 0) & (proba <= 1))


def test_proxy_zero_positive_single_class_failure():
    X = np.random.default_rng(1).normal(size=(20, 5))
    y = np.zeros(20, dtype=int)  # all negative
    proxy = LogisticRegressionProxy()
    with pytest.raises(SingleClassError):
        proxy.fit(X, y)
    assert proxy.train_result.status == "single_class_failure"
    assert not proxy.is_trained  # no classifier produced


def test_proxy_zero_negative_single_class_failure():
    X = np.random.default_rng(2).normal(size=(20, 5))
    y = np.ones(20, dtype=int)  # all positive
    proxy = LogisticRegressionProxy()
    with pytest.raises(SingleClassError):
        proxy.fit(X, y)
    assert proxy.train_result.status == "single_class_failure"


def test_predict_on_empty_returns_empty():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 4))
    y = np.array([0, 1] * 20)
    X[y == 1] += 2
    proxy = LogisticRegressionProxy()
    proxy.fit(X, y)
    out = proxy.predict_proba_positive(np.empty((0, 4)))
    assert out.shape == (0,)


def test_metrics_perfect_predictions():
    y_true = np.array([0, 0, 1, 1])
    proba = np.array([0.1, 0.2, 0.9, 0.8])
    m = evaluate_predictions(y_true, proba, threshold=0.5)
    assert m.precision == pytest.approx(1.0)
    assert m.recall == pytest.approx(1.0)
    assert m.f1 == pytest.approx(1.0)
    assert m.average_precision == pytest.approx(1.0)
    assert m.confusion == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}


def test_metrics_all_wrong():
    y_true = np.array([0, 0, 1, 1])
    proba = np.array([0.9, 0.8, 0.1, 0.2])
    m = evaluate_predictions(y_true, proba, threshold=0.5)
    assert m.recall == pytest.approx(0.0)
    assert m.confusion == {"tn": 0, "fp": 2, "fn": 2, "tp": 0}


def test_metrics_empty_raises():
    with pytest.raises(ValueError):
        evaluate_predictions(np.array([]), np.array([]))


def test_metrics_length_mismatch_raises():
    with pytest.raises(ValueError):
        evaluate_predictions(np.array([0, 1]), np.array([0.5]))


def test_acquisition_efficiency():
    e = acquisition_efficiency(positives_found=3, n_acquired=100)
    assert e["positives_per_label"] == pytest.approx(0.03)
    assert acquisition_efficiency(0, 0)["positives_per_label"] == 0.0


def test_hashing_features_deterministic_sparse():
    f1 = HashingFeatures(seed=0)
    f2 = HashingFeatures(seed=0)
    texts = ["hello world", "threat token here", "another comment"]
    X1, X2 = f1.transform(texts), f2.transform(texts)
    import scipy.sparse as sp
    assert sp.issparse(X1)  # Step 3A: sparse by default (no .toarray())
    assert (X1 != X2).nnz == 0  # identical sparse matrices


def test_hashing_features_dense_option():
    f = HashingFeatures(seed=0, dense=True)
    X = f.transform(["hello world", "a b c"])
    assert isinstance(X, np.ndarray) and X.shape == (2, 2**12)

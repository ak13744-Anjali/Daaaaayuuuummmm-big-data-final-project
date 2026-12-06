"""Step 7: evaluation. Two views, as in the two papers:
  * LTS view: positive-class F1 / P / R (+ AP) of the proxy against GOLD on the full held-out test split;
  * Chung view: on the enriched test_llm subsample (prevalence-weighted), F1_proxy vs F1_LLM (teacher vs gold),
    relative accuracy F1_proxy / F1_LLM, and the gate |F1_proxy - F1_LLM| <= t (Definition 4.1)."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from .student import predict_from_snapshot


def metrics(y, p, w=None, thr=0.5) -> dict:
    y = np.asarray(y)
    yhat = (np.asarray(p) >= thr).astype(int)
    out = {
        "f1": f1_score(y, yhat, sample_weight=w, zero_division=0),
        "macro_f1": f1_score(y, yhat, sample_weight=w, average="macro", zero_division=0),
        "precision": precision_score(y, yhat, sample_weight=w, zero_division=0),
        "recall": recall_score(y, yhat, sample_weight=w, zero_division=0),
    }
    if 0 < y.sum() < len(y):
        out["ap"] = average_precision_score(y, p, sample_weight=w)
        out["auc"] = roc_auc_score(y, p, sample_weight=w)
    else:
        out["ap"] = out["auc"] = float("nan")
    return {k: float(v) for k, v in out.items()}


def evaluate_snapshot(snap, X_test, y_test, X_tl, y_tl, w_tl, teacher_tl, gate_t) -> dict:
    p_test = predict_from_snapshot(snap, X_test)
    p_tl = predict_from_snapshot(snap, X_tl)
    m = {f"test_{k}": v for k, v in metrics(y_test, p_test).items()}
    proxy = metrics(y_tl, p_tl, w_tl)
    llm = metrics(y_tl, teacher_tl.astype(float), w_tl)
    agree = metrics(teacher_tl, p_tl, w_tl)          # proxy vs teacher labels (Chung's "relative" framing)
    m.update({f"tl_proxy_{k}": v for k, v in proxy.items()})
    m.update({"tl_llm_f1": llm["f1"], "tl_llm_macro_f1": llm["macro_f1"],
              "tl_llm_precision": llm["precision"], "tl_llm_recall": llm["recall"],
              "tl_agree_f1": agree["f1"]})
    m["rel_acc"] = proxy["f1"] / llm["f1"] if llm["f1"] > 0 else float("nan")
    m["rel_acc_macro"] = proxy["macro_f1"] / llm["macro_f1"] if llm["macro_f1"] > 0 else float("nan")
    m["gate_pass"] = bool(abs(proxy["f1"] - llm["f1"]) <= gate_t)
    m["gate_pass_macro"] = bool(abs(proxy["macro_f1"] - llm["macro_f1"]) <= gate_t)
    m["degenerate"] = bool(snap["degenerate"])
    return m


def gold_ceiling(X_pool, y_pool, X_test, y_test, C=1.0, max_n=200_000, seed=0) -> dict:
    """LR trained on gold labels of the whole pool (subsampled to max_n, all positives kept): the best this embedding
    + student can do. No arm should beat it by more than noise; if one does, suspect leakage (checked in C7)."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y_pool))
    if len(idx) > max_n:
        pos = idx[y_pool == 1]
        neg = rng.choice(idx[y_pool == 0], max_n - len(pos), replace=False)
        idx = np.concatenate([pos, neg])
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(X_pool[idx], y_pool[idx])
    return metrics(y_test, m.predict_proba(X_test)[:, 1])

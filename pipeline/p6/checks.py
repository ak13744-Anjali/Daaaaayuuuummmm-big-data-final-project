"""Checkpoints C0-C7. Each function runs inside `with h.step(...)` and calls h.check / h.record / h.freeze.
Thresholds are arguments with defaults so the doc and the code cannot drift: the defaults ARE the spec."""
from __future__ import annotations

import hashlib
import platform
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, cohen_kappa_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .cluster import cluster_hash
from .harness import CheckFailed
from .samplers import PoolView
from .splits import enrich_weights, id_hash


# ============================================================ C0 environment + config
def check_env(h, cfg):
    try:
        cfg.validate()
        ok, err = True, None
    except AssertionError as e:
        ok, err = False, str(e)
    h.check("config valid", ok, value=err)
    import sklearn
    h.record("versions", {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                          "sklearn": sklearn.__version__, "platform": platform.platform()})
    h.freeze("config_hash", cfg.hash())
    rounds = (max(cfg.budgets) - cfg.seed_batch) // cfg.batch
    h.check("bandit has >= 1.5 pulls per arm", rounds >= 1.5 * cfg.n_clusters, value=rounds,
            expect=f">= {1.5 * cfg.n_clusters:.0f} rounds for K={cfg.n_clusters}", severity="warn")


# ============================================================ C1 embeddings
def check_embeddings(h, name, df, X, id_col, dim=384, norm_tol=1e-2, encoder=None, text_col=None,
                     n_spot=32, spot_min_cos=0.99, seed=0):
    rng = np.random.default_rng(seed)
    n = len(df)
    h.check(f"{name}: rows aligned with parquet", X.shape[0] == n, value=X.shape[0], expect=n)
    h.check(f"{name}: dim", X.ndim == 2 and X.shape[1] == dim, value=X.shape, expect=dim)
    finite = all(np.isfinite(X[i:i + 200_000]).all() for i in range(0, X.shape[0], 200_000))
    h.check(f"{name}: all finite", finite)
    norms = np.concatenate([np.linalg.norm(X[i:i + 200_000], axis=1) for i in range(0, X.shape[0], 200_000)])
    dev = float(np.abs(norms - 1).max())
    h.check(f"{name}: L2-normalised (max |norm-1|)", dev <= norm_tol, value=dev, expect=f"<= {norm_tol}")
    h.check(f"{name}: no zero vectors", int((norms < 1e-6).sum()) == 0, value=int((norms < 1e-6).sum()))
    ids = df[id_col].astype(str)
    h.check(f"{name}: ids unique", ids.is_unique, value=int(ids.duplicated().sum()))
    s = rng.choice(n, min(2000, n), replace=False)
    t = rng.choice(n, min(2000, n), replace=False)
    cos = np.sum(X[s] * X[t], axis=1)
    h.check(f"{name}: not collapsed (mean random-pair cos)", 0.0 < cos.mean() < 0.95 and cos.std() > 0.02,
            value=(round(float(cos.mean()), 3), round(float(cos.std()), 3)), expect="mean in (0, 0.95), std > 0.02")
    if text_col is not None:
        dup = float(df[text_col].duplicated().mean())
        h.check(f"{name}: exact duplicate texts", dup <= 0.05, value=dup, expect="<= 5%", severity="warn")
    if encoder is not None and text_col is not None:
        k = rng.choice(n, min(n_spot, n), replace=False)
        E = np.asarray(encoder(df[text_col].iloc[k].tolist()), dtype=np.float32)
        spot = np.sum(E * X[k], axis=1) / (np.linalg.norm(E, axis=1) * norms[k])
        h.check(f"{name}: re-encode spot check (row alignment + same model)", spot.min() >= spot_min_cos,
                value=round(float(spot.min()), 4), expect=f">= {spot_min_cos}")
    else:
        h.check(f"{name}: re-encode spot check", False, value="skipped (no encoder passed)", severity="warn")
    h.freeze(f"{name}/emb_fingerprint",
             {"shape": list(X.shape), "sha_head": hashlib.sha256(np.ascontiguousarray(X[:1000]).tobytes()).hexdigest()[:16]})


# ============================================================ C2 predicate / gold labels
def check_predicate(h, bundle, spec, min_pos=100, cv_max=20_000, auc_fail=0.70, auc_warn=0.80,
                    lexical_warn=0.80, scifact_recall=None, seed=0):
    y = bundle.gold
    n, npos = len(y), int(y.sum())
    rate = npos / n
    h.check("gold is binary", set(np.unique(y)).issubset({0, 1}))
    h.check("aligned arrays", len(bundle.X) == len(bundle.ids) == len(bundle.groups) == len(bundle.text) == n)
    h.check("positive rate in expected range", spec.expected_rate[0] <= rate <= spec.expected_rate[1],
            value=rate, expect=spec.expected_rate)
    h.check("enough positives to evaluate", npos >= min_pos, value=npos, expect=f">= {min_pos}")
    h.freeze(f"{bundle.name}/prevalence", round(rate, 6))
    if spec.role == "needle":
        h.check("needle regime (<= 5% positives)", rate <= 0.05, value=rate, severity="warn")
    if spec.grouped:
        g = pd.Series(y).groupby(bundle.groups).sum()
        h.record("groups", {"n_groups": int(len(g)), "groups_with_pos": int((g > 0).sum())})
        h.check("no single group holds > 10% of positives", g.max() <= max(0.10 * npos, 1),
                value=int(g.max()), severity="warn")
    if scifact_recall is not None:
        h.check("SciFact top-K gold recall (pre-filter ceiling)", scifact_recall >= 0.85, value=scifact_recall,
                expect=">= 0.85 (warn < 0.95)")
        h.check("SciFact top-K gold recall >= 0.95", scifact_recall >= 0.95, value=scifact_recall, severity="warn")

    # learnability: can LR on these embeddings separate gold at all? (diagnostic, gold never reaches an arm)
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    pos = rng.choice(pos, min(len(pos), cv_max // 4), replace=False)
    neg = rng.choice(np.flatnonzero(y == 0), min(int((y == 0).sum()), cv_max - len(pos)), replace=False)
    idx = np.concatenate([pos, neg])
    w = enrich_weights(y[idx], rate)
    p = cross_val_predict(LogisticRegression(class_weight="balanced", max_iter=2000), bundle.X[idx], y[idx],
                          cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
    auc = roc_auc_score(y[idx], p)
    ap = average_precision_score(y[idx], p, sample_weight=w)
    h.check("learnable from embeddings: gold-CV ROC-AUC", auc >= auc_fail, value=round(auc, 4),
            expect=f">= {auc_fail} (warn < {auc_warn})")
    h.check("gold-CV ROC-AUC comfortable", auc >= auc_warn, value=round(auc, 4), severity="warn")
    h.record("gold-CV AP at population prevalence", round(float(ap), 4))

    # lexical shortcut: does one token/bigram already solve it? then neither LLM nor sampler matters
    txt = pd.Series(bundle.text[idx]).astype(str)
    cv = CountVectorizer(binary=True, min_df=5, max_features=50_000, ngram_range=(1, 2), lowercase=True)
    T = cv.fit_transform(txt)
    yy = y[idx]
    wpos, wneg = w[yy == 1][0] if (yy == 1).any() else 1.0, w[yy == 0][0]
    tp = np.asarray(T[yy == 1].sum(0)).ravel() * wpos
    fp = np.asarray(T[yy == 0].sum(0)).ravel() * wneg
    P = (yy == 1).sum() * wpos
    f1 = 2 * tp / np.maximum(tp + fp + P, 1e-9)
    j = int(f1.argmax())
    h.check("no single-token shortcut", f1[j] < lexical_warn, value=(cv.get_feature_names_out()[j], round(float(f1[j]), 3)),
            expect=f"best token F1 < {lexical_warn}", severity="warn")
    return {"auc": auc, "ap": ap, "best_token_f1": float(f1[j])}


# ============================================================ C3 splits + leakage
def check_splits(h, bundle, sp, cfg, grouped, near_dup_cos=0.98, n_near=1000, seed=0):
    y, g, n = bundle.gold, bundle.groups, len(bundle)
    parts = {"test": sp.test, "dev": sp.dev, "pool": sp.pool, "dropped": sp.dropped}
    allp = np.concatenate(list(parts.values()))
    h.check("splits partition the dataset", len(allp) == n and len(np.unique(allp)) == n,
            value=(len(allp), len(np.unique(allp))), expect=n)
    h.check("pilot subset of dev", np.isin(sp.pilot, sp.dev).all())
    h.check("test_llm subset of test", np.isin(sp.test_llm, sp.test).all())
    if grouped:
        gt, gd, gp = set(g[sp.test]), set(g[np.concatenate([sp.dev, sp.dropped])]), set(g[sp.pool])
        h.check("no group leakage test<->pool", not (gt & gp), value=len(gt & gp))
        h.check("no group leakage test<->dev", not (gt & gd), value=len(gt & gd))
        h.check("no group leakage dev<->pool", not (gd & gp), value=len(gd & gp))
    p = y.mean()
    pt = y[sp.test].mean()
    tol = max(0.2 * p, 3 * np.sqrt(p * (1 - p) / max(len(sp.test), 1)))
    h.check("test prevalence matches population", abs(pt - p) <= tol, value=round(pt, 5),
            expect=f"{p:.5f} ± {tol:.5f}")
    h.check("test size ~ test_frac", abs(len(sp.test) / n - cfg.test_frac) <= 0.05 or bundle.name.startswith("scifact"),
            value=round(len(sp.test) / n, 3))
    dpos = int(y[sp.dev].sum())
    h.check("dev positives >= 30", dpos >= 30, value=dpos)
    h.check("dev positives >= 100 (stable LTS reward)", dpos >= 100, value=dpos, severity="warn")
    ppos = int(y[sp.pool].sum())
    h.check("pool still holds >= 30 needles", ppos >= 30, value=ppos)
    h.record("sizes", {k: len(v) for k, v in sp.as_dict().items()} | {"pool_pos": ppos, "dev_pos": dpos,
             "pilot_pos": int(y[sp.pilot].sum()), "test_llm_pos": int(y[sp.test_llm].sum()),
             "pool_prevalence": round(float(y[sp.pool].mean()), 6)})
    # exact text duplicates across pool/test
    tset = pd.Series(bundle.text[sp.test]).str.strip().str.lower()
    pset = set(pd.Series(bundle.text[sp.pool]).str.strip().str.lower())
    dup = float(tset.isin(pset).mean())
    h.check("exact test texts also in pool", dup <= 0.02, value=round(dup, 4), expect="<= 2% (warn > 0.5%)")
    h.check("exact test texts also in pool (tight)", dup <= 0.005, value=round(dup, 4), severity="warn")
    # near duplicates in embedding space (sampled)
    rng = np.random.default_rng(seed)
    s = rng.choice(sp.test, min(n_near, len(sp.test)), replace=False)
    best = np.full(len(s), -1.0, dtype=np.float32)
    Q = bundle.X[s]
    for i in range(0, len(sp.pool), 100_000):
        best = np.maximum(best, (bundle.X[sp.pool[i:i + 100_000]] @ Q.T).max(0))
    if bundle.name.startswith("scifact"):
        h.record("near-dup check", "skipped for pair features (abstracts are shared by design)")
    else:
        nd = float((best >= near_dup_cos).mean())
        h.check("near-duplicate test rows (cos >= %.2f to pool)" % near_dup_cos, nd <= 0.02, value=round(nd, 4),
                expect="<= 2%", severity="warn")
    for k, v in sp.as_dict().items():
        h.freeze(f"{bundle.name}/split/{k}", id_hash(bundle.ids[v]))


# ============================================================ C4 clustering
def check_clusters(h, name, labels, pool_gold, cfg):
    sizes = np.bincount(labels)
    K = len(sizes)
    h.check("K >= 2 clusters after merging", K >= 2, value=K)
    h.check("every cluster can supply a full batch", sizes.min() >= cfg.batch, value=int(sizes.min()),
            expect=f">= {cfg.batch}")
    share = sizes.max() / sizes.sum()
    h.check("largest cluster <= 35% of pool", share <= 0.35, value=round(float(share), 3), severity="warn")
    h.record("cluster sizes", sorted(sizes.tolist()))
    h.freeze(f"{name}/clusters", cluster_hash(labels))
    # gold diagnostics: offline only, never passed to a sampler
    prev = np.bincount(labels, weights=pool_gold, minlength=K) / sizes
    p = pool_gold.mean()
    lift = float(prev.max() / p) if p > 0 else float("nan")
    top = np.argsort(-prev)[: max(1, K // 5)]
    conc = float(pool_gold[np.isin(labels, top)].sum() / max(pool_gold.sum(), 1))
    h.check("positives concentrate in some cluster (max lift >= 2)", lift >= 2, value=round(lift, 2),
            expect=">= 2, else LTS has nothing to exploit: expect LTS ~ AL", severity="warn")
    h.record("share of positives in top-20% clusters", round(conc, 3))
    return {"lift": lift, "concentration": conc, "K": K}


# ============================================================ C5 teacher pilot
def check_teacher_pilot(h, teacher, y_gold, y_teacher, prevalence, repeat_agree=None,
                        usd_per_call=None, projected_calls=None, usd_cap=None, soft=None):
    y_gold, y_teacher = np.asarray(y_gold), np.asarray(y_teacher)
    bad = float((y_teacher < 0).mean())
    h.check("parse failures <= 1%", bad <= 0.01, value=bad)
    yt = np.where(y_teacher < 0, 0, y_teacher)
    kappa = float(cohen_kappa_score(y_gold, yt))
    h.check("Cohen kappa teacher vs gold", kappa >= 0.5, value=round(kappa, 3), expect=">= 0.5 (warn < 0.7)")
    h.check("Cohen kappa comfortable", kappa >= 0.7, value=round(kappa, 3), severity="warn")
    npos, nneg = int((y_gold == 1).sum()), int((y_gold == 0).sum())
    tpr = float(yt[y_gold == 1].mean())
    fpr = float(yt[y_gold == 0].mean())
    fpr_ub = max(fpr, 3.0 / max(nneg, 1))            # rule of three when no FP is observed
    prec = tpr * prevalence / max(tpr * prevalence + fpr * (1 - prevalence), 1e-12)
    prec_ub = tpr * prevalence / max(tpr * prevalence + fpr_ub * (1 - prevalence), 1e-12)
    f1_pop = 2 * prec * tpr / max(prec + tpr, 1e-12)
    h.check("teacher recall (TPR)", tpr >= 0.7, value=round(tpr, 3), expect=">= 0.7")
    h.record("teacher FPR on pilot negatives", {"fpr": round(fpr, 4), "fpr_upper": round(fpr_ub, 4), "n_neg": nneg})
    h.check("teacher precision at population prevalence", prec >= 0.5, value=round(prec, 3),
            expect=">= 0.5: at needle prevalence FPR, not TPR, decides label quality")
    h.check("teacher precision at prevalence (FPR upper bound)", prec_ub >= 0.5, value=round(prec_ub, 3),
            severity="warn")
    h.record("teacher F1 at population prevalence (estimate of F1_LLM)", round(f1_pop, 3))
    if repeat_agree is not None:
        h.check("teacher deterministic on re-query", repeat_agree >= 0.95, value=repeat_agree, expect=">= 0.95")
    if usd_per_call is not None and projected_calls is not None and usd_cap is not None:
        proj = usd_per_call * projected_calls
        h.check("projected teacher cost within cap", proj <= usd_cap, value=round(proj, 2), expect=f"<= {usd_cap}")
    if soft is not None:
        bins = pd.cut(soft, [-0.01, 0.1, 0.3, 0.5, 0.7, 1.0])
        h.record("teacher positive rate by soft-label bin", pd.Series(yt).groupby(bins, observed=False).mean().round(3).to_dict())
    h.freeze(f"{teacher.predicate_key}/prompt_hash", teacher.ph)
    return {"kappa": kappa, "tpr": tpr, "fpr": fpr, "prec_at_prev": prec, "f1_at_prev": f1_pop}


# ============================================================ C6 loop invariants (raises immediately)
class LoopGuard:
    def __init__(self, h, pool_global_idx, forbidden_global_idx):
        self.h = h
        self.pool_global = np.asarray(pool_global_idx)
        self.forbidden = set(np.asarray(forbidden_global_idx).tolist())
        self.seed_hashes = {}
        self.rounds_checked = 0
        if hasattr(PoolView, "gold") or "gold" in PoolView.__slots__:
            self._fail("PoolView exposes gold to samplers")

    def _fail(self, msg):
        self.h.check(msg, False)
        raise CheckFailed(msg)

    def seed_batch(self, arm, seed, ids, pos):
        if self.forbidden and not self.forbidden.isdisjoint(self.pool_global[pos].tolist()):
            self._fail(f"{arm}/s{seed}: seed batch contains a test/dev row")
        hs = id_hash(ids)
        if seed in self.seed_hashes and self.seed_hashes[seed] != hs:
            self._fail(f"seed batch differs across arms at seed {seed} ({arm})")
        self.seed_hashes[seed] = hs

    def round(self, arm, seed, ctx, pos, b, n_before, B_max):
        tag = f"{arm}/s{seed}/r{ctx.round}"
        if pos.ndim != 1 or len(pos) != b:
            self._fail(f"{tag}: batch size {len(pos)} != {b}")
        if pos.min() < 0 or pos.max() >= len(ctx.X):
            self._fail(f"{tag}: position out of pool range")
        if len(np.unique(pos)) != len(pos):
            self._fail(f"{tag}: duplicate rows within batch")
        if (ctx.labels[pos] >= 0).any():
            self._fail(f"{tag}: re-labelling an already labelled row")
        if n_before + len(pos) > B_max:
            self._fail(f"{tag}: budget overflow {n_before + len(pos)} > {B_max}")
        if self.forbidden and not self.forbidden.isdisjoint(self.pool_global[pos].tolist()):
            self._fail(f"{tag}: selected a test/dev row")
        self.rounds_checked += 1


def check_run(h, res, cfg):
    tag = f"{res.arm}/s{res.seed}"
    B = max(cfg.budgets)
    h.check(f"{tag}: requests == budget", res.requests == B, value=res.requests, expect=B)
    h.check(f"{tag}: no row labelled twice", len(np.unique(res.order)) == len(res.order))
    h.check(f"{tag}: snapshot at every budget", sorted(res.snapshots) == sorted(cfg.budgets),
            value=sorted(res.snapshots))
    pf = [r["pos_found"] for r in res.rounds]
    h.check(f"{tag}: positives found monotone", all(a <= b for a, b in zip(pf, pf[1:])))
    if res.bandit is not None:
        h.check(f"{tag}: bandit pulls == adaptive rounds", sum(res.bandit["pulls"]) == len(res.rounds) - 1)
    deg = [r["round"] for r in res.rounds if r["degenerate"]]
    h.check(f"{tag}: student non-degenerate at final budget", not res.rounds[-1]["degenerate"],
            value=f"degenerate rounds: {deg[:10]}", severity="warn")


# ============================================================ C7 evaluation sanity
def check_eval(h, df, cfg, ceiling, arms, anchor=False, labelled_global=None, test_global=None, cache_stats=None,
               ap_slack=0.03):
    if labelled_global is not None and test_global is not None:
        leak = len(set(labelled_global) & set(test_global))
        h.check("no labelled row is a test row", leak == 0, value=leak)
    exp = len(arms) * len(cfg.seeds) * len(cfg.budgets)
    h.check("all (arm, seed, budget) cells present", len(df) == exp, value=len(df), expect=exp)
    num = df.select_dtypes("number")
    h.check("metrics finite (except AP/AUC on degenerate)",
            np.isfinite(num.drop(columns=[c for c in num if c.endswith(("_ap", "_auc")) or c.startswith("rel_acc")])).all().all())
    # AP, not F1@0.5: a balanced LR fit on the whole (needle-rare) pool over-predicts at 0.5, so an arm trained on
    # an enriched sample can legitimately beat the ceiling's F1@0.5. Ranking quality (AP) is the real upper bound.
    over = df[df.test_ap > ceiling["ap"] + ap_slack]
    h.check(f"no arm beats the gold-trained ceiling by > {ap_slack} AP (leakage tripwire)", over.empty,
            value=over[["arm", "seed", "budget", "test_ap"]].to_dict("records")[:5], expect=f"<= {ceiling['ap'] + ap_slack:.3f}")
    sd = df.groupby(["arm", "budget"]).test_f1.std().max()
    h.check("seed std of test F1 <= 0.10", sd <= 0.10, value=round(float(sd), 3), severity="warn")
    if anchor:
        r = df[(df.arm == "random") & (df.budget == max(cfg.budgets))].rel_acc.mean()
        h.check("anchor: random arm reproduces Chung (rel. acc >= 0.85 at max budget)", r >= 0.85,
                value=round(float(r), 3), expect="Chung Toxic Conversations: 1.006", severity="warn")
    if cache_stats is not None:
        bad = cache_stats["parse_fail"] / max(cache_stats["billed_calls"], 1)
        h.check("teacher parse-failure rate over the whole study <= 1%", bad <= 0.01, value=round(bad, 4))
        h.record("ledger", cache_stats)

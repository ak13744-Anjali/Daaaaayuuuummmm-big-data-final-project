"""FAST-LTS — LTS-inspired sampler with a logistic-regression proxy in the loop.

The project's adaptation of LTS. LTS (Barbosa et al., SIGMOD
2025) clusters once, uses a Thompson-sampling bandit to pick clusters, prefers
model-predicted-positive rows within a cluster, and retrains each round; it uses
a BERT proxy. FAST-LTS keeps that structure but swaps BERT for class-weighted
logistic regression over frozen BGE embeddings so retraining is ~milliseconds
(the "fast" in FAST-LTS). It also seeds retrieval with the query embedding.

Frozen defaults (docs/history/DECISION_LOG.md D-040; recommended where the proposal was silent):
  - n_clusters = 50 (k-means on acquisition-pool embeddings ONLY; predicate-
    independent; cached by the runner across methods/seeds).
  - batch_size = 25; budgets 100/250/500/1000 (consistency with S0-S3).
  - Cold start: until BOTH classes are acquired, fill batches from the frozen
    query-similarity order (same cold-start rule as S2/S3). All cold-start
    labels count toward the budget.
  - Posterior update timing: Beta(alpha,beta) per cluster updated AFTER each
    acquired label (alpha += positive, beta += negative); prior Beta(1,1).
  - Within-batch allocation: for each of the 25 slots, Thompson-sample a reward
    theta_c ~ Beta(alpha_c,beta_c) for every non-exhausted cluster, pick the
    argmax cluster, then take its highest LR-scored unlabeled record (ties by
    id). Per-slot resampling = stochastic cluster allocation (the bandit).
  - Within-cluster selection: highest current LR P(positive); before a model
    exists (cold start) use query similarity.
  - Cluster exhaustion: a cluster with no unlabeled records left is removed from
    the Thompson draw.
  - Seeds: sampler `seed` drives both k-means-independent RNG and Thompson draws.

Leakage-safe: reads ONLY the AcquisitionContext (ids + SamplerFeatures
embeddings + its own acquired (id,label) history + request_label). k-means is
fit on pool embeddings (features), never on labels. The LR proxy trains only on
acquired GOLD labels; query similarity / cluster rewards only ORDER candidates —
no pseudo-labels. (Runner additionally reconciles against the gold store.)
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression

from .base import AcquisitionResult, Sampler
from .context import AcquisitionContext
from .query_sampler import cosine_rank


class FastLTS(Sampler):
    name = "FAST_LTS"
    batch_size = 25

    def __init__(self, query_id, query_vec, *, seed=0, n_clusters=50,
                 proxy_cfg=None, cluster_labels=None):
        self.query_id = query_id
        self.query_vec = np.asarray(query_vec, dtype=float)
        self.seed = seed
        self.n_clusters = n_clusters
        self.proxy_cfg = proxy_cfg or {"class_weight": "balanced", "C": 1.0, "max_iter": 1000}
        # Optional precomputed cluster assignment (ID-aligned to pool_ids), so the
        # runner can fit k-means ONCE per dataset and reuse across methods/seeds.
        self._cluster_labels = cluster_labels

    def _fit_clusters(self, X: np.ndarray) -> np.ndarray:
        if self._cluster_labels is not None:
            return np.asarray(self._cluster_labels)
        k = min(self.n_clusters, X.shape[0])
        km = KMeans(n_clusters=k, random_state=0, n_init=10)
        return km.fit_predict(X)

    def acquire(self, ctx: AcquisitionContext, **_) -> AcquisitionResult:
        sf = ctx.sampler_features()
        if sf is None:
            raise ValueError("FAST-LTS requires SamplerFeatures in the context")
        pool_ids = sf.pool_ids
        X = sf.embeddings
        idx = {rid: k for k, rid in enumerate(pool_ids)}
        rng = np.random.default_rng(self.seed)

        clusters = self._fit_clusters(X)            # pool-only, label-free
        n_c = int(clusters.max()) + 1
        # unlabeled ids per cluster (as lists we shrink as we acquire)
        cluster_members = {c: [] for c in range(n_c)}
        for rid, c in zip(pool_ids, clusters):
            cluster_members[int(c)].append(rid)

        query_order, query_sim = cosine_rank(self.query_vec, X, pool_ids)
        sim_of = {rid: float(query_sim[idx[rid]]) for rid in pool_ids}

        acquired: set[str] = set()
        alpha = np.ones(n_c)   # Beta prior (1,1) per cluster
        beta = np.ones(n_c)
        query_ptr = 0

        def both_classes_seen() -> bool:
            labs = ctx.acquired_labels()
            return labs.size > 0 and len(set(labs.tolist())) >= 2

        def take(rid):
            if rid is None or rid in acquired or ctx.remaining_budget <= 0:
                return None
            y = ctx.request_label(rid)
            acquired.add(rid)
            c = int(clusters[idx[rid]])
            # posterior update after each acquired label
            if y == 1:
                alpha[c] += 1
            else:
                beta[c] += 1
            return y

        def cluster_unlabeled(c):
            lst = cluster_members[c]
            # lazily drop acquired; keep deterministic order
            if lst and any(r in acquired for r in lst):
                cluster_members[c] = [r for r in lst if r not in acquired]
            return cluster_members[c]

        def best_in_cluster(c, score_fn):
            members = cluster_unlabeled(c)
            if not members:
                return None
            # highest score, tie-break by id ascending (deterministic)
            return min(members, key=lambda r: (-score_fn(r), r))

        def fit_proxy():
            ids_acq = ctx.acquired_ids()
            y = ctx.acquired_labels()
            clf = LogisticRegression(
                class_weight=self.proxy_cfg.get("class_weight", "balanced"),
                C=self.proxy_cfg.get("C", 1.0),
                max_iter=self.proxy_cfg.get("max_iter", 1000),
                random_state=self.seed)
            clf.fit(X[[idx[i] for i in ids_acq]], y)
            pos_col = list(clf.classes_).index(1)
            return clf, pos_col

        while ctx.remaining_budget > 0:
            cold = not both_classes_seen()
            if cold:
                # COLD START: query-similarity order (same rule as S2/S3).
                n = min(self.batch_size, ctx.remaining_budget)
                picked = 0
                while picked < n and query_ptr < len(query_order):
                    rid = query_order[query_ptr]; query_ptr += 1
                    if rid not in acquired:
                        take(rid); picked += 1
                continue

            # MODEL PHASE: fit LR once per batch, score pool, then Thompson-
            # allocate each of the 25 slots across clusters.
            clf, pos_col = fit_proxy()
            # cache scores for all unlabeled pool rows this batch
            rem_ids = [r for r in pool_ids if r not in acquired]
            if not rem_ids:
                break
            proba = clf.predict_proba(X[[idx[r] for r in rem_ids]])[:, pos_col]
            score = {r: float(p) for r, p in zip(rem_ids, proba)}
            score_fn = lambda r: score.get(r, sim_of[r])

            slots = min(self.batch_size, ctx.remaining_budget)
            for _ in range(slots):
                live = [c for c in range(n_c) if cluster_unlabeled(c)]
                if not live:
                    break
                # Thompson draw per live cluster; pick argmax sampled reward.
                theta = {c: rng.beta(alpha[c], beta[c]) for c in live}
                c_star = max(live, key=lambda c: (theta[c], -c))
                rid = best_in_cluster(c_star, score_fn)
                if rid is None:
                    continue
                take(rid)

        return self._finalize(ctx, method=self.name, extra={
            "query_id": self.query_id, "seed": self.seed,
            "n_clusters": int(n_c), "batch_size": self.batch_size})

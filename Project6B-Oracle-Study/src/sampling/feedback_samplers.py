"""S2 greedy relevance feedback and S3 exploration-balanced feedback.

Both acquire in batches of 25. Cold start: until BOTH classes have been
acquired, continue in the frozen S1 query-similarity order (all cold-start
labels count toward the budget). Once both classes are seen, fit LR on acquired
(id, label) pairs, score the remaining unlabeled pool by predicted positive
probability, and acquire the top batch (deterministic tie-break by id). Refit
after each batch.

S3 is IDENTICAL to S2 except each 25-label batch is 19 exploit + 6 uniform-random
from the remaining unlabeled pool. This 19/6 split applies in BOTH phases:
  - cold start: 19 exploit slots use the frozen query ranking, 6 are uniform-
    random (seeded); cold-start status is re-checked at batch boundaries;
  - model phase: 19 exploit slots use the model's top predicted-positive, 6 are
    uniform-random.
All 25 count toward the budget. No duplicates. (Corrected in Stage 3B: the
earlier v1 took all 25 cold-start picks from query order — see
results/step3b_jigsaw_threat_v1_coldstart_deviation/DEVIATION.md.)

Leakage-safe: the sampler sees ONLY the AcquisitionContext — pool ids, permitted
SamplerFeatures embeddings, its own acquired (id,label) history, and
request_label. It NEVER sees gold labels of unselected rows, and the LR it fits
internally uses only labels it has itself acquired.

Pseudo-positives: there are NONE. The internal LR is trained strictly on
acquired GOLD labels returned by request_label; query similarity only ORDERS
candidates, it never becomes a training label. (A2: the runner additionally
reconciles against the store's authoritative record.)
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from .base import AcquisitionResult, Sampler
from .context import AcquisitionContext
from .query_sampler import cosine_rank


class _FeedbackBase(Sampler):
    batch_size = 25

    def __init__(self, query_id, query_vec, *, seed=0, proxy_cfg=None):
        self.query_id = query_id
        self.query_vec = np.asarray(query_vec, dtype=float)
        self.seed = seed
        self.proxy_cfg = proxy_cfg or {"class_weight": "balanced", "C": 1.0, "max_iter": 1000}

    # subclasses define how many of each batch are exploit vs explore
    def _n_explore(self) -> int:
        return 0

    def acquire(self, ctx: AcquisitionContext, **_) -> AcquisitionResult:
        sf = ctx.sampler_features()
        if sf is None:
            raise ValueError("feedback samplers require SamplerFeatures in the context")
        pool_ids = sf.pool_ids
        X = sf.embeddings  # read-only, ID-aligned
        idx = {rid: k for k, rid in enumerate(pool_ids)}
        rng = np.random.default_rng(self.seed)

        # Frozen S1 query order (deterministic), used for cold start + exploit
        # ordering before a model exists.
        query_order, _sims = cosine_rank(self.query_vec, X, pool_ids)

        acquired: set[str] = set()
        n_explore = self._n_explore()
        n_exploit = self.batch_size - n_explore
        query_pos = 0  # pointer into query_order for cold-start / exploit fallback

        def both_classes_seen() -> bool:
            labs = ctx.acquired_labels()
            return labs.size > 0 and len(set(labs.tolist())) >= 2

        def take(rid: str) -> bool:
            if rid in acquired or ctx.remaining_budget <= 0:
                return False
            ctx.request_label(rid)
            acquired.add(rid)
            return True

        def next_query_ids(n: int) -> list[str]:
            """Next `n` unacquired ids in frozen query order."""
            nonlocal query_pos
            out = []
            while len(out) < n and query_pos < len(query_order):
                rid = query_order[query_pos]
                query_pos += 1
                if rid not in acquired:
                    out.append(rid)
            return out

        def explore_picks(n: int) -> list[str]:
            """`n` unique uniform-random ids from the remaining unlabeled pool,
            using the sampler's seeded RNG. Deterministic order: sorted by id."""
            if n <= 0:
                return []
            pool_left = [r for r in pool_ids if r not in acquired]
            if not pool_left:
                return []
            k = min(n, len(pool_left))
            chosen = rng.choice(pool_left, size=k, replace=False)
            return sorted(str(c) for c in chosen)  # deterministic apply order

        while ctx.remaining_budget > 0:
            this_batch = min(self.batch_size, ctx.remaining_budget)
            # Per-batch split: exploit gets n_exploit, explore gets n_explore,
            # scaled down if the final batch is partial.
            b_exploit = min(n_exploit, this_batch)
            b_explore = this_batch - b_exploit  # 0 for S2; up to n_explore for S3

            if not both_classes_seen():
                # COLD START: 19 exploit from frozen query order + 6 random (S3).
                for rid in next_query_ids(b_exploit):
                    take(rid)
                for rid in explore_picks(min(b_explore, ctx.remaining_budget)):
                    take(rid)
                continue  # re-check cold-start status at the next batch boundary

            # MODEL PHASE: fit LR on ACQUIRED GOLD labels only (no pseudo-labels).
            ids_acq = ctx.acquired_ids()
            y_acq = ctx.acquired_labels()
            clf = LogisticRegression(
                class_weight=self.proxy_cfg.get("class_weight", "balanced"),
                C=self.proxy_cfg.get("C", 1.0),
                max_iter=self.proxy_cfg.get("max_iter", 1000),
                random_state=self.seed,
            )
            clf.fit(X[[idx[i] for i in ids_acq]], y_acq)
            pos_col = list(clf.classes_).index(1)

            rem_ids = [r for r in pool_ids if r not in acquired]
            if not rem_ids:
                break
            scores = clf.predict_proba(X[[idx[r] for r in rem_ids]])[:, pos_col]
            order = sorted(range(len(rem_ids)), key=lambda k: (-scores[k], rem_ids[k]))
            ranked_rem = [rem_ids[k] for k in order]

            # EXPLOIT: top predicted-positive.
            for rid in ranked_rem[:b_exploit]:
                if ctx.remaining_budget <= 0:
                    break
                take(rid)
            # EXPLORE (S3 only): uniform random from remaining unlabeled pool.
            for rid in explore_picks(min(b_explore, ctx.remaining_budget)):
                take(rid)

        return self._finalize(ctx, method=self.name,
                              extra={"query_id": self.query_id, "seed": self.seed,
                                     "batch_size": self.batch_size, "n_explore": n_explore})


class S2GreedyFeedback(_FeedbackBase):
    name = "S2_greedy"

    def _n_explore(self) -> int:
        return 0


class S3ExploreBalanced(_FeedbackBase):
    name = "S3_explore"

    def _n_explore(self) -> int:
        return 6  # 19 exploit + 6 explore per 25-label batch

"""Step 6: the three arms. Same seed batch, same budget, same student, same teacher cache; only `select` differs.

Positions are pool-local (0..n_pool-1). Samplers receive a PoolView, which has no gold field, so a sampler cannot
read pool gold by construction (C6 also asserts this).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score


class PoolView:
    __slots__ = ("X", "row_ids", "labels", "model", "round")

    def __init__(self, X, row_ids):
        self.X = X
        self.row_ids = row_ids
        self.labels = np.full(len(X), -1, dtype=np.int8)   # teacher labels, -1 = unlabelled
        self.model = None                                  # latest student, trained on all labels so far
        self.round = 0

    @property
    def unlabeled(self):
        return np.flatnonzero(self.labels < 0)


def _proba(model, X):
    return model.predict_proba(X)[:, 1]


def _fill(rng, ctx, chosen, b):
    """Top up `chosen` to size b with uniform draws from the remaining unlabelled pool."""
    if len(chosen) >= b:
        return chosen[:b], 0
    rest = np.setdiff1d(ctx.unlabeled, chosen, assume_unique=False)
    extra = rng.choice(rest, min(b - len(chosen), len(rest)), replace=False)
    return np.concatenate([chosen, extra]), len(extra)


class RandomArm:
    """Chung's default sampler for AI.IF: uniform random. Also the project baseline."""
    name = "random"

    def reset(self, ctx, rng, **_):
        pass

    def select(self, ctx, b, rng):
        u = ctx.unlabeled
        return rng.choice(u, min(b, len(u)), replace=False), {}

    def observe(self, ctx, info, y_batch):
        pass


class StratifiedALArm:
    """Chung-style 'AL (Stratified)': score the whole unlabelled pool with the current proxy, split it into the
    predicted-positive (minority) and predicted-negative strata, always draw al_minority_frac * b from the
    minority stratum (uniform within the stratum), rest from the majority stratum. Full-pool scoring every round is
    exactly the cost Chung's Table 10 measures, so it is timed separately."""
    name = "strat_al"

    def __init__(self, minority_frac: float):
        self.frac = minority_frac

    def reset(self, ctx, rng, **_):
        pass

    def select(self, ctx, b, rng):
        u = ctx.unlabeled
        if ctx.model is None or getattr(ctx.model, "degenerate", False):
            return rng.choice(u, min(b, len(u)), replace=False), {"fallback_random": True}
        p = _proba(ctx.model, ctx.X[u])
        pos, neg = u[p >= 0.5], u[p < 0.5]
        n_pos = min(int(round(self.frac * b)), len(pos))
        take = rng.choice(pos, n_pos, replace=False) if n_pos else np.empty(0, int)
        n_neg = min(b - n_pos, len(neg))
        take = np.concatenate([take, rng.choice(neg, n_neg, replace=False)])
        take, filled = _fill(rng, ctx, take, b)
        return take, {"minority_stratum": len(pos), "minority_taken": n_pos, "filled": filled}

    def observe(self, ctx, info, y_batch):
        pass


class LTSArm:
    """LTS (Barbosa et al. Alg. 1 + sample selection) with the shared LR student instead of fine-tuned BERT.
    arms = clusters; theta_i ~ Beta(alpha + wins_i, beta + losses_i); pull argmax; inside the cluster score with the
    current *base* model, take predicted positives (highest p first) up to max_pos_frac * b, fill with random rows of
    the same cluster. Reward 'improve': 1 if the retrained model beats the best validation score so far (then it
    becomes the base model), else 0 and the previous base model is kept for scoring. All labels are kept either way
    (they are paid for). Decay all arms by delta after every update."""
    name = "lts"

    def __init__(self, clusters, alpha, beta, decay, max_pos_frac, reward, val_metric, baseline, val=None,
                 fill="cluster"):
        self.c = np.asarray(clusters)
        self.K = int(self.c.max()) + 1
        self.alpha, self.beta, self.decay = alpha, beta, decay
        self.max_pos_frac, self.reward, self.val_metric = max_pos_frac, reward, val_metric
        self.baseline = baseline
        self.fill = fill
        self.val = val   # (X_dev, y_dev_gold, w_dev): LTS uses ~500 expert gold labels for its reward
        if reward == "improve" and val is None:
            raise ValueError("reward='improve' needs a gold validation set")

    def _score(self, model):
        Xv, yv, wv = self.val
        if getattr(model, "degenerate", False):
            return 0.0
        p = _proba(model, Xv)
        if self.val_metric == "ap":
            return float(average_precision_score(yv, p, sample_weight=wv))
        return float(f1_score(yv, (p >= 0.5).astype(int), sample_weight=wv, zero_division=0))

    def reset(self, ctx, rng, **_):
        self.wins = np.zeros(self.K)
        self.losses = np.zeros(self.K)
        self.pulls = np.zeros(self.K, dtype=int)
        self.rewards = []
        self.base_model = ctx.model
        if self.reward == "improve":
            seed_ok = ctx.model is not None and not getattr(ctx.model, "degenerate", False)
            # LTS: baseline 0.5 until the first model exists, then the first model's score
            self.best = self._score(ctx.model) if seed_ok else self.baseline

    def select(self, ctx, b, rng):
        u_mask = ctx.labels < 0
        avail = np.bincount(self.c[u_mask], minlength=self.K)
        theta = rng.beta(self.alpha + self.wins, self.beta + self.losses)
        theta[avail == 0] = -np.inf
        a = int(np.argmax(theta))
        cand = np.flatnonzero(u_mask & (self.c == a))
        m = self.base_model
        if m is None or getattr(m, "degenerate", False):
            take = rng.choice(cand, min(b, len(cand)), replace=False)
            n_pos = 0
        else:
            p = _proba(m, ctx.X[cand])
            n_pos = min(int(round(self.max_pos_frac * b)), int((p >= 0.5).sum()), len(cand))
            top = cand[np.argsort(-p, kind="stable")[:n_pos]]
            if self.fill == "global":   # negatives/diversity from the whole pool, positives from the cluster
                take = top
            else:
                rest = np.setdiff1d(cand, top)
                take = np.concatenate([top, rng.choice(rest, min(b - n_pos, len(rest)), replace=False)])
        take, filled = _fill(rng, ctx, take, b)
        self.pulls[a] += 1
        return take, {"cluster": a, "cluster_unlabeled": int(avail[a]), "prioritised": int(n_pos), "filled": filled}

    def observe(self, ctx, info, y_batch):
        a = info["cluster"]
        if self.reward == "yield":
            r = float(np.mean(y_batch == 1))
            self.base_model = ctx.model
        else:
            s = self._score(ctx.model)
            r = 1.0 if s > self.best else 0.0
            if r:
                self.best, self.base_model = s, ctx.model
            info["val_score"] = s
        self.wins[a] += r
        self.losses[a] += 1.0 - r
        self.wins *= self.decay
        self.losses *= self.decay
        self.rewards.append(r)
        info["reward"] = r

"""Synthetic haystack for the smoke test: 25 topics, positives concentrated in 3 topics (+ rare scattered ones),
so LTS has clusters to exploit. Text is random words (no lexical shortcut)."""
import numpy as np

from p6.data import Bundle


def make_synthetic(n=40_000, d=384, topics=25, needle_topics=(3, 11, 19), in_rate=0.15, out_rate=0.001,
                   grouped=False, seed=0, name="synthetic/needle"):
    rng = np.random.default_rng(seed)
    C = rng.normal(size=(topics, d))
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    u = rng.normal(size=d)
    u /= np.linalg.norm(u)
    t = rng.integers(0, topics, n)
    rate = np.where(np.isin(t, needle_topics), in_rate, out_rate)
    y = (rng.random(n) < rate).astype(np.int8)
    X = C[t] * 1.0 + rng.normal(scale=0.06, size=(n, d)) + 0.25 * u * y[:, None]
    X = (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)
    vocab = np.array([f"w{i}" for i in range(3000)])
    text = np.array([" ".join(rng.choice(vocab, 12)) for _ in range(n)], dtype=object)
    ids = np.array([f"r{i}" for i in range(n)])
    groups = np.array([f"g{i // 40}" for i in range(n)]) if grouped else ids.copy()
    return Bundle(name, ids, X, y, groups, text)

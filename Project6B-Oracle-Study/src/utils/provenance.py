"""Provenance & fingerprinting (Steps 1.4, 1.3).

Records exactly what produced a result so it can be reproduced and audited:
  - git commit + dirty flag + diff hash (1.4),
  - SHA-256 of a config file (query config, protocol),
  - SHA-256 fingerprints of a dataset's ids / texts / labels (1.3).
"""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Sequence

import numpy as np


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_strings(values: Sequence[str]) -> str:
    h = hashlib.sha256()
    for v in values:
        h.update(str(v).encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def dataset_fingerprint(ids, texts, labels) -> dict:
    """Separate SHA-256 over ids, texts, and labels (order-sensitive).

    Order-sensitive on purpose: the canonical record order is part of identity.
    """
    ids = [str(i) for i in ids]
    texts = [str(t) for t in texts]
    labels = [int(x) for x in np.asarray(labels).tolist()]
    return {
        "n_rows": len(ids),
        "ids_sha256": _hash_strings(ids),
        "texts_sha256": _hash_strings(texts),
        "labels_sha256": _hash_strings([str(x) for x in labels]),
        "n_positive": int(sum(labels)),
    }


def crn_seed(dataset: str, setting: str, budget: int, k: int, m: int) -> int:
    """Deterministic common-random-number seed (P0.3).

    SHA-256 over (dataset, setting, budget, k, m) ONLY — NOT the sampler method
    or acquisition seed — so any two runs that acquired the same (k positives,
    m negatives) in the same dataset setting/budget share the SAME matched-
    control draws. Reproducible across fresh Python processes (unlike built-in
    hash(), which is salted per process).
    """
    key = f"{dataset}|{setting}|{int(budget)}|{int(k)}|{int(m)}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    return int.from_bytes(digest[:8], "big") % (2**31)


def git_provenance() -> dict:
    """Commit, dirty flag, and (if dirty) a hash of the diff (1.4)."""
    def _run(args):
        return subprocess.check_output(args, stderr=subprocess.DEVNULL).decode().strip()

    out = {"commit": None, "dirty": None, "diff_sha256": None}
    try:
        out["commit"] = _run(["git", "rev-parse", "HEAD"])
        status = _run(["git", "status", "--porcelain"])
        out["dirty"] = bool(status)
        if out["dirty"]:
            diff = subprocess.check_output(
                ["git", "diff", "HEAD"], stderr=subprocess.DEVNULL
            )
            out["diff_sha256"] = hashlib.sha256(diff).hexdigest()
            out["dirty_note"] = (
                "working tree had uncommitted changes when this run executed; "
                "diff hash recorded. Prefer committing before official runs."
            )
    except Exception as exc:  # pragma: no cover
        out["error"] = repr(exc)
    return out

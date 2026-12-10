"""Reproducible seeding.

A single entry point to seed Python, NumPy, and (if present) PyTorch, plus a
helper to create an isolated NumPy Generator so components do not share mutable
global RNG state.
"""
from __future__ import annotations

import os
import random

import numpy as np


def set_global_seed(seed: int) -> None:
    """Seed all global RNGs we rely on. Call once at run start."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)
    except Exception:
        # torch is optional for pure-sampling tests.
        pass


def make_rng(seed: int) -> np.random.Generator:
    """Return an independent NumPy Generator (preferred over global np.random).

    Using an explicit Generator keeps samplers deterministic and isolated: two
    components with the same seed get reproducible, non-interfering streams.
    """
    return np.random.default_rng(seed)

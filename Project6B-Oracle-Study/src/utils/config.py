"""Experiment configuration loading (YAML).

Configs are plain data: dataset, predicate, method, budgets, seeds,
hyperparameters, paths. Loaded with yaml.safe_load (no arbitrary object
construction, no unsafe deserialization).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)  # safe_load: no custom tags / object creation
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a mapping, got {type(cfg).__name__}")
    return cfg

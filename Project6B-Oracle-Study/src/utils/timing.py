"""Wall-clock timing helpers.

`Timer` is a context manager accumulating named stage durations so we can report
the efficiency decomposition (embedding / sampling / training / inference)
required by the experiment design.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field


@dataclass
class Timer:
    """Accumulates named wall-clock stage timings (seconds)."""

    stages: dict[str, float] = field(default_factory=dict)

    @contextmanager
    def stage(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start
            self.stages[name] = self.stages.get(name, 0.0) + elapsed

    @property
    def total(self) -> float:
        return sum(self.stages.values())

    def as_dict(self) -> dict[str, float]:
        d = dict(self.stages)
        d["total_wall_clock_s"] = self.total
        return d


@contextmanager
def timed(label: str = "elapsed"):
    """Lightweight single-block timer yielding a dict updated on exit."""
    out: dict[str, float] = {}
    start = time.perf_counter()
    try:
        yield out
    finally:
        out[label] = time.perf_counter() - start

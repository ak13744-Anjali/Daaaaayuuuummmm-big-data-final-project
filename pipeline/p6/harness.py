"""Checkpoint harness: every pipeline step runs inside `with h.step("C3 splits"):`.

- `check(...)` with severity "fail" aborts the step (CheckFailed) after all checks in the step have run,
  so one run shows every problem at once instead of one per rerun.
- severity "warn" is logged and printed but does not stop the pipeline.
- `freeze(key, value)` writes a value to the manifest on the first run and asserts equality on every later run
  (split hashes, cluster hashes, prompt hashes, observed prevalences). This is what makes reruns provably identical.
Everything goes to <run_dir>/checks.jsonl (append-only) and <run_dir>/manifest.json.
"""
from __future__ import annotations

import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np


class CheckFailed(RuntimeError):
    pass


def _j(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (list, tuple)):
        return [_j(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _j(x) for k, x in v.items()}
    return v


class Harness:
    def __init__(self, run_dir, manifest_path=None, verbose=True):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.run_dir / "checks.jsonl"
        self.manifest_path = Path(manifest_path) if manifest_path else self.run_dir / "manifest.json"
        self.manifest = json.loads(self.manifest_path.read_text()) if self.manifest_path.exists() else {}
        self.verbose = verbose
        self._step = None
        self._fails: list[str] = []
        self.summary: dict[str, dict] = {}

    # ---------------------------------------------------------------- logging
    def _log(self, rec: dict) -> None:
        rec = {"t": time.time(), "step": self._step, **_j(rec)}
        with open(self.log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def _print(self, tag, name, value, expect):
        if self.verbose:
            ev = "" if expect is None else f"  expect {expect}"
            vv = "" if value is None else f"  = {value}"
            print(f"[{self._step}] {tag:<5} {name}{vv}{ev}")

    # ---------------------------------------------------------------- API
    @contextmanager
    def step(self, name: str):
        prev_step, prev_fails = self._step, self._fails
        self._step, self._fails = name, []
        t0 = time.perf_counter()
        try:
            yield self
        finally:
            dt = time.perf_counter() - t0
            fails = list(self._fails)
            self.summary[name] = {"fails": fails, "seconds": round(dt, 3)}
            self._log({"event": "step_end", "fails": fails, "seconds": dt})
            self._step, self._fails = prev_step, prev_fails
        if fails:
            raise CheckFailed(f"{name}: {len(fails)} failed check(s): {fails}")

    def check(self, name: str, ok, value=None, expect=None, severity: str = "fail") -> bool:
        ok = bool(ok)
        tag = "PASS" if ok else ("FAIL" if severity == "fail" else "WARN")
        self._log({"event": "check", "name": name, "ok": ok, "severity": severity,
                   "value": value, "expect": expect})
        self._print(tag, name, _short(value), expect)
        if not ok and severity == "fail":
            self._fails.append(name)
        return ok

    def record(self, name: str, value) -> None:
        self._log({"event": "record", "name": name, "value": value})
        self._print("INFO", name, _short(value), None)

    def freeze(self, key: str, value) -> bool:
        value = _j(value)
        if key not in self.manifest:
            self.manifest[key] = value
            self.manifest_path.write_text(json.dumps(self.manifest, indent=1, sort_keys=True))
            self.record(f"froze {key}", value)
            return True
        return self.check(f"frozen {key} unchanged", self.manifest[key] == value,
                          value=value, expect=self.manifest[key])


def _short(v):
    if isinstance(v, float):
        return round(v, 5)
    if isinstance(v, (np.floating,)):
        return round(float(v), 5)
    s = repr(_j(v))
    return s if len(s) <= 160 else s[:157] + "..."

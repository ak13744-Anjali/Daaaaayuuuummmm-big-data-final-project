"""Step 5: the teacher (Gemini Flash) behind a persistent label cache and a cost ledger.

Cache key = (predicate, row_id, model, prompt_hash). Consequences:
  * a row selected by two arms (or two seeds) is billed once and gets the same label in both: arms are compared on
    identical labels, so label noise is not a confound between arms;
  * per-arm accounting counts *requests* (what the arm would pay alone, used for the budget axis), the ledger also
    reports *billed* calls (cache misses, what the project actually pays).
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

PROMPT_TEMPLATE = """You are labelling rows for a database filter.

Predicate: {predicate}

Decide whether the predicate is TRUE for the text below. Judge only the text itself.
{few_shot}
Text:
\"\"\"{text}\"\"\"

Respond with JSON: {{"label": "yes"}} if the predicate is true, {{"label": "no"}} otherwise."""


def prompt_hash(model: str, predicate: str, few_shot: str) -> str:
    return hashlib.sha256(f"{model}\x00{PROMPT_TEMPLATE}\x00{predicate}\x00{few_shot}".encode()).hexdigest()[:16]


class LabelCache:
    def __init__(self, path: str):
        self._lock = threading.Lock()
        self.con = sqlite3.connect(path, check_same_thread=False)
        self.con.execute("""CREATE TABLE IF NOT EXISTS labels (
            key TEXT PRIMARY KEY, predicate TEXT, row_id TEXT, model TEXT, prompt_hash TEXT,
            label INTEGER, raw TEXT, in_tok INTEGER, out_tok INTEGER, latency REAL, ts REAL)""")
        self.con.commit()

    @staticmethod
    def key(predicate, row_id, model, ph):
        return f"{predicate}|{row_id}|{model}|{ph}"

    def get_many(self, keys):
        out = {}
        with self._lock:
            for i in range(0, len(keys), 900):
                chunk = keys[i:i + 900]
                q = f"SELECT key, label FROM labels WHERE key IN ({','.join('?' * len(chunk))})"
                out.update(dict(self.con.execute(q, chunk).fetchall()))
        return out

    def put(self, rec: dict):
        with self._lock:
            self.con.execute("INSERT OR REPLACE INTO labels VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                             (rec["key"], rec["predicate"], rec["row_id"], rec["model"], rec["prompt_hash"],
                              rec["label"], rec["raw"], rec["in_tok"], rec["out_tok"], rec["latency"], time.time()))
            self.con.commit()

    def stats(self, predicate=None):
        q = "SELECT COUNT(*), SUM(in_tok), SUM(out_tok), SUM(label = -1), AVG(latency) FROM labels"
        args = ()
        if predicate:
            q += " WHERE predicate = ?"
            args = (predicate,)
        n, i, o, bad, lat = self.con.execute(q, args).fetchone()
        return {"billed_calls": n or 0, "in_tok": i or 0, "out_tok": o or 0, "parse_fail": bad or 0,
                "mean_latency_s": lat or 0.0}


class Teacher:
    """Base class: subclasses implement _call(text) -> (label in {0,1,-1}, raw, in_tok, out_tok)."""
    model = "base"

    def __init__(self, predicate_key: str, predicate_text: str, cache: LabelCache, few_shot: str = "",
                 workers: int = 8):
        self.predicate_key, self.predicate_text, self.few_shot = predicate_key, predicate_text, few_shot
        self.cache, self.workers = cache, workers
        self.ph = prompt_hash(self.model, predicate_text, few_shot)
        self.requests = 0       # all label requests through this object (arms count their own)

    def prompt(self, text: str) -> str:
        fs = f"\nExamples:\n{self.few_shot}\n" if self.few_shot else ""
        return PROMPT_TEMPLATE.format(predicate=self.predicate_text, few_shot=fs, text=text)

    def label(self, row_ids, texts) -> np.ndarray:
        """Returns int8 labels; -1 = unparseable after retries (treated as 0 downstream, rate checked in C5/C7)."""
        row_ids = [str(r) for r in row_ids]
        self.requests += len(row_ids)
        keys = [LabelCache.key(self.predicate_key, r, self.model, self.ph) for r in row_ids]
        have = self.cache.get_many(keys)
        todo = [i for i, k in enumerate(keys) if k not in have]

        def work(i):
            t0 = time.perf_counter()
            lab, raw, it, ot = self._call(texts[i])
            self.cache.put({"key": keys[i], "predicate": self.predicate_key, "row_id": row_ids[i],
                            "model": self.model, "prompt_hash": self.ph, "label": int(lab), "raw": raw,
                            "in_tok": it, "out_tok": ot, "latency": time.perf_counter() - t0})
            return i, int(lab)

        if todo:
            with ThreadPoolExecutor(self.workers) as ex:
                for i, lab in ex.map(work, todo):
                    have[keys[i]] = lab
        return np.array([have[k] for k in keys], dtype=np.int8)


class GeminiTeacher(Teacher):
    """temperature 0 + JSON schema + thinking off: deterministic, ~1 output token of content, no reasoning tokens.
    Pin the exact model id (e.g. 'gemini-2.5-flash', what Chung used) and never change it mid-study:
    the model id is part of the cache key and the frozen prompt hash."""

    def __init__(self, *args, model: str = "gemini-2.5-flash", api_key: str | None = None, **kw):
        self.model = model
        super().__init__(*args, **kw)
        from google import genai
        from google.genai import types
        self._types = types
        self.client = genai.Client(api_key=api_key or os.environ["GEMINI_API_KEY"])
        self.gen_cfg = types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=16,
            response_mime_type="application/json",
            response_schema=types.Schema(type=types.Type.OBJECT,
                                         properties={"label": types.Schema(type=types.Type.STRING,
                                                                           enum=["yes", "no"])},
                                         required=["label"]),
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        )

    def _call(self, text: str):
        last = ""
        for attempt in range(5):
            try:
                r = self.client.models.generate_content(model=self.model, contents=self.prompt(text),
                                                        config=self.gen_cfg)
                last = r.text or ""
                lab = json.loads(last)["label"].strip().lower()
                um = r.usage_metadata
                return (1 if lab == "yes" else 0 if lab == "no" else -1, last,
                        int(um.prompt_token_count or 0), int(um.candidates_token_count or 0))
            except Exception as e:  # rate limits, transient 5xx, malformed JSON
                last = f"{type(e).__name__}: {e}"[:500]
                time.sleep(min(60, 2 ** attempt))
        return -1, last, 0, 0


class SimulatedTeacher(Teacher):
    """Noisy oracle for the synthetic smoke test and for label-noise ablations. Deterministic per row id."""
    model = "simulated"

    def __init__(self, *args, gold_by_id: dict, fnr: float, fpr: float, **kw):
        super().__init__(*args, **kw)
        self.gold_by_id, self.fnr, self.fpr = gold_by_id, fnr, fpr
        self.workers = 1

    def label(self, row_ids, texts=None):
        ids = [str(r) for r in row_ids]
        return super().label(ids, ids)   # pass ids as "texts" so _call can see the id

    def _call(self, row_id):
        g = self.gold_by_id[row_id]
        u = int(hashlib.md5(f"{row_id}|{self.ph}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        lab = (1 - g) if (u < (self.fnr if g == 1 else self.fpr)) else g
        return int(lab), "sim", 0, 0

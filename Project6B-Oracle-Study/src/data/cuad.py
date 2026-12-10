"""CUAD loader + passage builder (confirmatory predicate, frozen protocol).

Implements the scheme frozen in docs/PREREGISTRATION.md §2–§3:

  - Positive kinds = CUAD's own competitive-restriction family, EXACTLY 3:
        "Non-Compete", "Exclusivity", "No-Solicit Of Customers".
    (No data-dependent category removal.)
  - Each contract is split into passages of AT MOST 256 BGE tokens, cut on
    sentence boundaries, so no passage exceeds the frozen embedder window
    (max_length=256). Adjacent passages never cross a contract boundary.
  - A passage is POSITIVE FOR A KIND iff its character range overlaps an
    expert-annotated span for that kind by >= 1 character. Union positive = any
    of the 3 kinds. A passage may carry multiple kinds (multi-label, handled by
    src.evaluation.diversity).
  - Split BY CONTRACT (65/35, split_seed=0): no passage from one contract is in
    both the pool and the test set.

Source. CUAD v1 (Hendrycks et al. 2021, arXiv:2103.06268), The Atticus Project,
CC BY 4.0. Loaded from the HuggingFace SQuAD-style release
`theatticusproject/cuad` (each record: contract `title`, full `context`, a
category `question`, and `answers` = {text:[...], answer_start:[...]}), or from a
local official `CUADv1.json` (same SQuAD structure). CUAD text is UNTRUSTED and
is only ever read as data.

NO auto-download of gated data and NO API calls here; `datasets.load_dataset`
fetches the public CC-BY release. The read-only sanity checks required before any
sampler run (exact category strings, per-kind counts, union prevalence,
contract-level split) are provided by `cuad_readonly_report`.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .schema import DatasetBundle, validate_frame
from .splits import split_fingerprint
from ..utils.provenance import dataset_fingerprint

# The 3 frozen competitive-restriction kinds (PREREGISTRATION §3). These are the
# CANONICAL CUAD category strings; the loader matches a record's category to one
# of these by normalised comparison (see _match_kind) so it is robust to the
# "Document Name-" prefixes CUAD puts in its question/category fields.
CUAD_KINDS = ("Non-Compete", "Exclusivity", "No-Solicit Of Customers")

MAX_BGE_TOKENS = 256  # must equal the frozen embedder max_length


class CUADLoaderError(RuntimeError):
    pass


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())


# Exact-match set keyed by the normalised CANONICAL category string.
_KIND_BY_NORM = {_norm(k): k for k in CUAD_KINDS}


def _category_suffix(squad_id: str) -> str:
    """The authoritative CUAD category = the part of the SQuAD question id after
    the last '__' separator. CUAD ids look like
    '<CONTRACT TITLE>__<Category>', one question per category per contract.
    """
    return str(squad_id).split("__")[-1].strip()


def _match_kind(squad_id: str) -> str | None:
    """Map a CUAD question to one of the 3 frozen kinds by EXACT category-suffix
    equality. A substring match on the question TEXT
    wrongly mapped 'Competitive Restriction Exception' (whose text names all
    three kinds as carve-outs) to No-Solicit Of Customers, inflating it from 36
    to 118 pool positives, and was replaced. Exact suffix equality excludes the exception and any
    other category (e.g. 'No-Solicit Of Employees').
    """
    return _KIND_BY_NORM.get(_norm(_category_suffix(squad_id)))


# ------------------------------------------------------------- raw loading ----
def _load_squad_records(hf_name: str, local_json: str | Path | None, split: str):
    """Yield SQuAD-style records with keys: title, context, question, answers.

    answers = {"text": [...], "answer_start": [...]}.
    """
    if local_json is not None:
        data = json.loads(Path(local_json).read_text())
        for article in data["data"]:
            title = article.get("title", "")
            for para in article["paragraphs"]:
                context = para["context"]
                for qa in para["qas"]:
                    yield {"title": title, "context": context,
                           "id": qa.get("id", ""),
                           "question": qa.get("question", ""),
                           "answers": qa.get("answers", {"text": [], "answer_start": []})}
        return
    # HuggingFace SQuAD-style release.
    from datasets import load_dataset
    ds = load_dataset(hf_name, split=split)
    for r in ds:
        yield {"title": r.get("title", ""), "context": r["context"],
               "id": r.get("id", ""),
               "question": r.get("question", ""),
               "answers": r["answers"]}


@dataclass
class _Contract:
    title: str
    context: str
    # kind -> list of (start_char, end_char) expert spans
    spans: dict


def _gather_contracts(records) -> dict:
    """Collapse SQuAD records into one _Contract per title, with per-kind spans
    for the 3 frozen kinds only. A contract's `context` is identical across its
    category questions, so we keep the first non-empty one."""
    contracts: dict[str, _Contract] = {}
    for rec in records:
        title = rec["title"] or "unknown"
        kind = _match_kind(rec.get("id", ""))
        c = contracts.get(title)
        if c is None:
            c = _Contract(title=title, context=rec["context"] or "",
                          spans={k: [] for k in CUAD_KINDS})
            contracts[title] = c
        if not c.context and rec["context"]:
            c.context = rec["context"]
        if kind is None:
            continue
        for t, st in _iter_answer_spans(rec["answers"]):
            st = int(st); en = st + len(str(t))
            if en > st:
                c.spans[kind].append((st, en))
    return contracts


def _iter_answer_spans(answers):
    """Yield (text, answer_start) pairs from either SQuAD format:
      - official CUAD_v1.json: a LIST of {"text":..., "answer_start":...};
      - HF-metric style: a DICT {"text":[...], "answer_start":[...]}.
    """
    if answers is None:
        return
    if isinstance(answers, dict):
        texts = answers.get("text", []) or []
        starts = answers.get("answer_start", []) or []
        for t, st in zip(texts, starts):
            if t is not None and st is not None:
                yield t, st
    elif isinstance(answers, (list, tuple)):
        for a in answers:
            if isinstance(a, dict):
                t = a.get("text"); st = a.get("answer_start")
                if t is not None and st is not None:
                    yield t, st


# ----------------------------------------------- sentence-boundary passages ---
_SENT_SPLIT = re.compile(r"(?<=[.!?;:\n])\s+")


def _sentence_spans(text: str):
    """Return (start,end) char spans of sentence-ish chunks. Splits on sentence
    punctuation / newlines, keeping offsets exact (no text mutation)."""
    spans = []
    pos = 0
    for m in _SENT_SPLIT.finditer(text):
        end = m.start()
        if end > pos:
            spans.append((pos, end))
        pos = m.end()
    if pos < len(text):
        spans.append((pos, len(text)))
    return spans or [(0, len(text))]


def build_passages(context: str, tokenizer, max_tokens: int = MAX_BGE_TOKENS):
    """Greedily pack whole sentences into passages of <= max_tokens BGE tokens.

    A sentence longer than max_tokens on its own is hard-split at a token
    boundary (still exact char offsets) so no passage ever exceeds the window.
    Returns a list of (passage_text, start_char, end_char).
    """
    sents = _sentence_spans(context)
    passages = []
    cur_start = None
    cur_end = None
    cur_tokens = 0

    def _tok_len(s, e):
        # token count WITHOUT special tokens (BGE adds CLS/SEP at embed time;
        # max_length=256 includes them, so we budget 254 for content). Use 254.
        return len(tokenizer(context[s:e], add_special_tokens=False)["input_ids"])

    budget = max_tokens - 2
    for (s, e) in sents:
        n = _tok_len(s, e)
        if n > budget:
            # flush current, then hard-split this long sentence by tokens
            if cur_start is not None:
                passages.append((context[cur_start:cur_end], cur_start, cur_end))
                cur_start = cur_end = None; cur_tokens = 0
            enc = tokenizer(context[s:e], add_special_tokens=False,
                            return_offsets_mapping=True)
            offs = enc["offset_mapping"]
            i = 0
            while i < len(offs):
                j = min(i + budget, len(offs))
                a = s + offs[i][0]
                b = s + offs[j - 1][1]
                passages.append((context[a:b], a, b))
                i = j
            continue
        if cur_start is None:
            cur_start, cur_end, cur_tokens = s, e, n
        elif cur_tokens + n <= budget:
            cur_end = e; cur_tokens += n
        else:
            passages.append((context[cur_start:cur_end], cur_start, cur_end))
            cur_start, cur_end, cur_tokens = s, e, n
    if cur_start is not None:
        passages.append((context[cur_start:cur_end], cur_start, cur_end))
    return passages


def _overlaps(a0, a1, b0, b1) -> bool:
    return a0 < b1 and b0 < a1


# ------------------------------------------------------------- public API ----
def load_cuad(
    *,
    hf_name: str = "theatticusproject/cuad",
    local_json: str | Path | None = None,
    split: str = "train",
    split_seed: int = 0,
    test_frac: float = 0.35,
    tokenizer=None,
    tokenizer_model: str = "BAAI/bge-small-en-v1.5",
    tokenizer_revision: str = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    max_tokens: int = MAX_BGE_TOKENS,
):
    """Build the CUAD passage DatasetBundle under the frozen protocol.

    Returns (bundle, kinds_of_id) where kinds_of_id: passage_id -> set of kinds
    (empty for negatives). The bundle label is the UNION positive.
    """
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_model, revision=tokenizer_revision)

    records = _load_squad_records(hf_name, local_json, split)
    contracts = _gather_contracts(records)
    if not contracts:
        raise CUADLoaderError("no CUAD contracts loaded (check source)")

    rows = []
    kinds_of_id = {}
    for title, c in contracts.items():
        passages = build_passages(c.context, tokenizer, max_tokens)
        for pi, (ptext, a, b) in enumerate(passages):
            if ptext is None or str(ptext).strip() == "":
                continue
            ks = set()
            for kind in CUAD_KINDS:
                for (s0, s1) in c.spans[kind]:
                    if _overlaps(a, b, s0, s1):
                        ks.add(kind); break
            rid = f"cuad::{title}::p{pi}"
            rows.append({"id": rid, "text": str(ptext), "label": 1 if ks else 0,
                         "contract": title})
            kinds_of_id[rid] = ks

    frame = pd.DataFrame(rows)
    validate_frame(frame)

    # split BY CONTRACT
    titles = sorted(frame["contract"].unique().tolist())
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(len(titles))
    n_test = int(round(len(titles) * test_frac))
    test_titles = set(titles[i] for i in perm[:n_test])
    is_test = frame["contract"].isin(test_titles)
    pool = frame.loc[~is_test].reset_index(drop=True)
    test = frame.loc[is_test].reset_index(drop=True)

    fp = split_fingerprint(pool, test)
    manifest = dataset_fingerprint(frame["id"].tolist(), frame["text"].tolist(),
                                   frame["label"].tolist())
    # per-kind pool counts (item-level, multi-label)
    pool_ids = set(pool["id"].tolist())
    pool_kind_counts = {k: 0 for k in CUAD_KINDS}
    N_pool_pos = 0
    for rid in pool_ids:
        ks = kinds_of_id.get(rid) or set()
        if ks:
            N_pool_pos += 1
            for k in ks:
                pool_kind_counts[k] += 1

    bundle = DatasetBundle(
        name="cuad",
        predicate="Does this passage restrict a party's competitive conduct?",
        train=pool.drop(columns=["contract"]),
        test=test.drop(columns=["contract"]),
        val=None,
        meta={
            "target": "competitive_restriction",
            "source": f"{hf_name} (CUAD v1, CC BY 4.0)" if local_json is None else str(local_json),
            "positive_kinds": list(CUAD_KINDS),
            "kinds_of_id": {k: sorted(v) for k, v in kinds_of_id.items()},
            "passage_scheme": f"<= {max_tokens} BGE tokens, sentence boundaries, "
                              "positive iff char-range overlaps an expert span",
            "split": "65/35 BY CONTRACT; split_seed=0; no contract in both sides",
            "split_seed": split_seed, "test_frac": test_frac,
            "split_fingerprint": fp, "dataset_manifest": manifest,
            "n_contracts": len(titles), "n_test_contracts": len(test_titles),
            "pool_positive_items": N_pool_pos, "pool_kind_counts": pool_kind_counts,
            "oracle": "SIMULATED GOLD-LABEL ORACLE — NOT LLM LABELING",
            "limitation": "single fixed contract-level split",
            "tokenizer": f"{tokenizer_model}@{tokenizer_revision[:8]}",
        },
    )
    return bundle, kinds_of_id


def cuad_readonly_report(bundle: DatasetBundle, kinds_of_id: dict) -> dict:
    """Read-only checks required BEFORE any sampler run (PREREGISTRATION §2)."""
    meta = bundle.meta
    dist = bundle.distribution()
    pkc = meta["pool_kind_counts"]
    per_kind_below_20 = {k: v for k, v in pkc.items() if v < 20}
    return {
        "category_strings_used": list(CUAD_KINDS),
        "n_contracts": meta["n_contracts"],
        "n_test_contracts": meta["n_test_contracts"],
        "pool_passages": dist["train"]["n"], "test_passages": dist["test"]["n"],
        "union_pool_prevalence": dist["train"]["prevalence"],
        "union_test_prevalence": dist["test"]["prevalence"],
        "pool_positive_items": meta["pool_positive_items"],
        "pool_per_kind_counts": pkc,
        "kinds_with_fewer_than_20_pool_positives": per_kind_below_20,
        "split_fingerprint": meta["split_fingerprint"],
        "passage_scheme": meta["passage_scheme"],
        "max_passage_tokens": MAX_BGE_TOKENS,
    }

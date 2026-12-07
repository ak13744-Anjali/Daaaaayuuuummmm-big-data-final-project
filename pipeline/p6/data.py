"""Step 1-2: load the frozen bge-small embeddings and turn each dataset into a predicate Bundle.

A Bundle is the only object later steps see: aligned (row_id, X, gold, group, text). Gold is attached here and is
stripped again before any sampler runs (see loop.PoolView).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Bundle:
    name: str
    ids: np.ndarray          # str, unique
    X: np.ndarray            # float32 (N, d); base embeddings are L2-normalised, SciFact pair features are not
    gold: np.ndarray         # int8 in {0,1}
    groups: np.ndarray       # str; == ids when ungrouped
    text: np.ndarray         # str, what the teacher reads
    soft: np.ndarray | None = None   # Civil Comments soft label, diagnostics only

    def __len__(self):
        return len(self.ids)


def load_embeddings(npy_path: str, parquet_path: str, id_col: str):
    """Returns (df, X float32). Row i of X must be row i of the parquet: checked in C1."""
    X = np.load(npy_path, mmap_mode="r")
    df = pd.read_parquet(parquet_path)
    if id_col not in df.columns:
        raise KeyError(f"{id_col} not in {list(df.columns)}")
    return df.reset_index(drop=True), np.ascontiguousarray(X, dtype=np.float32)


# ---------------------------------------------------------------- Jigsaw / Civil Comments
def build_jigsaw(df: pd.DataFrame, X: np.ndarray, label_col: str, id_col="id", text_col="comment_text") -> Bundle:
    gold = df[label_col].to_numpy().astype(np.int8)
    ids = df[id_col].astype(str).to_numpy()
    return Bundle(f"jigsaw/{label_col}", ids, X, gold, ids.copy(), df[text_col].astype(str).to_numpy())


def build_civil(df: pd.DataFrame, X: np.ndarray, label_col: str, id_col=None, text_col="text",
                threshold: float = 0.5) -> Bundle:
    soft = df[label_col].to_numpy().astype(np.float32)
    gold = (soft >= threshold).astype(np.int8)
    ids = (df[id_col].astype(str) if id_col else pd.Series(np.arange(len(df))).astype(str)).to_numpy()
    return Bundle(f"civil/{label_col}", ids, X, gold, ids.copy(), df[text_col].astype(str).to_numpy(), soft=soft)


# ---------------------------------------------------------------- CUAD
_SUFFIX = re.compile(r"_\d+$")


def cuad_clause_name(qa_id: str) -> str:
    """'<contract title>__<Clause Name>_3' -> 'Clause Name' (strips the separate_questions _N suffix)."""
    return _SUFFIX.sub("", qa_id.split("__", 1)[1]) if "__" in qa_id else _SUFFIX.sub("", qa_id)


def cuad_spans(qa: pd.DataFrame, id_col="id", title_col="title", answers_col="answers") -> pd.DataFrame:
    """Explode HF cuad-qa style answers {'text': [...], 'answer_start': [...]} into one row per span."""
    rows = []
    for qid, title, ans in qa[[id_col, title_col, answers_col]].itertuples(index=False):
        if isinstance(ans, str):
            ans = json.loads(ans)
        for t, s in zip(list(ans["text"]), list(ans["answer_start"])):
            rows.append((title, cuad_clause_name(qid), int(s), int(s) + len(t)))
    return pd.DataFrame(rows, columns=["title", "clause", "span_start", "span_end"])


def cuad_chunk_labels(chunks: pd.DataFrame, spans: pd.DataFrame, clause: str,
                      contract_col="title", start_col="start", end_col="end") -> np.ndarray:
    """Chunk positive iff any answer span of `clause` overlaps [start, end) of the chunk (same contract)."""
    sp = spans[spans.clause == clause]
    y = np.zeros(len(chunks), dtype=np.int8)
    by_contract = {t: g[["span_start", "span_end"]].to_numpy() for t, g in sp.groupby("title")}
    for t, idx in chunks.groupby(contract_col).indices.items():
        s = by_contract.get(t)
        if s is None:
            continue
        cs = chunks[start_col].to_numpy()[idx][:, None]
        ce = chunks[end_col].to_numpy()[idx][:, None]
        hit = (s[None, :, 0] < ce) & (s[None, :, 1] > cs)
        y[idx] = hit.any(axis=1)
    return y


def cuad_clause_table(chunks: pd.DataFrame, spans: pd.DataFrame, contract_col="title",
                      start_col="start", end_col="end") -> pd.DataFrame:
    """Per-clause chunk positive rate and contract coverage, used to pick the CUAD predicate in step 2."""
    out = []
    n_contracts = chunks[contract_col].nunique()
    for c in sorted(spans.clause.unique()):
        y = cuad_chunk_labels(chunks, spans, c, contract_col, start_col, end_col)
        out.append({"clause": c, "pos_chunks": int(y.sum()), "chunk_rate": float(y.mean()),
                    "contracts_with": int(spans[spans.clause == c].title.nunique()),
                    "contract_share": spans[spans.clause == c].title.nunique() / n_contracts})
    return pd.DataFrame(out).sort_values("chunk_rate").reset_index(drop=True)


def build_cuad(chunks: pd.DataFrame, X: np.ndarray, spans: pd.DataFrame, clause: str, id_col="chunk_id",
               contract_col="title", start_col="start", end_col="end", text_col="text") -> Bundle:
    gold = cuad_chunk_labels(chunks, spans, clause, contract_col, start_col, end_col)
    return Bundle(f"cuad/{clause}", chunks[id_col].astype(str).to_numpy(), X, gold,
                  chunks[contract_col].astype(str).to_numpy(), chunks[text_col].astype(str).to_numpy())


# ---------------------------------------------------------------- SciFact as a filter over (claim, abstract) pairs
def scifact_evidence(claims: pd.DataFrame, id_col="id", evidence_col="evidence") -> dict:
    """claim_id -> set(doc_id) of evidence docs (SUPPORT or CONTRADICT). cited_doc_ids are NOT positives."""
    out = {}
    for cid, ev in claims[[id_col, evidence_col]].itertuples(index=False):
        if isinstance(ev, str):
            ev = json.loads(ev) if ev else {}
        out[str(cid)] = {str(k) for k in (ev or {}).keys()}
    return out


def build_scifact_pairs(claim_ids, C: np.ndarray, claim_text, doc_ids, A: np.ndarray, doc_text,
                        evidence: dict, k: int = 100, name="scifact/evidence"):
    """Rows = top-k cosine candidates per claim (Chung's Top-K pre-filter, applied once to define the table).
    Features = [d * (c ⊙ a), cos(c, a)]: LR with uniform weights on c ⊙ a reproduces cosine ranking,
    so the student can only add to the retrieval baseline. Returns (Bundle, recall_at_k)."""
    claim_ids = np.asarray(claim_ids).astype(str)
    doc_ids = np.asarray(doc_ids).astype(str)
    S = C @ A.T
    top = np.argpartition(-S, kth=min(k, A.shape[0] - 1) - 1, axis=1)[:, :k]
    d = C.shape[1]
    feats, ids, gold, groups, text = [], [], [], [], []
    n_rel, n_hit = 0, 0
    for i, cid in enumerate(claim_ids):
        rel = evidence.get(cid, set())
        cand = top[i]
        n_rel += len(rel)
        n_hit += sum(doc_ids[j] in rel for j in cand)
        f = np.hstack([d * (C[i][None, :] * A[cand]), S[i, cand][:, None]])
        feats.append(f.astype(np.float32))
        ids.extend(f"{cid}::{doc_ids[j]}" for j in cand)
        gold.extend(int(doc_ids[j] in rel) for j in cand)
        groups.extend([cid] * len(cand))
        text.extend(f"Claim: {claim_text[i]}\n\nAbstract: {doc_text[j]}" for j in cand)
    recall = n_hit / max(n_rel, 1)
    b = Bundle(name, np.array(ids), np.vstack(feats), np.array(gold, dtype=np.int8),
               np.array(groups), np.array(text, dtype=object))
    return b, recall

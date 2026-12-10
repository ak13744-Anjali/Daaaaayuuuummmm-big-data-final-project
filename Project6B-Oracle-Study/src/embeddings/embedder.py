"""BGE-small-en-v1.5 embedding interface.

Implemented with `transformers` directly (DECISION_LOG D-013): tokenize ->
model -> CLS pooling -> L2 normalize. BGE uses the CLS token for sentence
embeddings. Runs on CPU or MPS. Deterministic (eval mode, no dropout).

Caching: embeddings are keyed by a fingerprint of (model id + revision +
normalization + exact input texts). Cache invalidates automatically if any of
those change. Cached as .npz on disk.

Step 1.5 constraint: do NOT embed whole datasets. `benchmark_throughput` embeds
a small representative subset and reports measured rows/sec.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


def text_fingerprint(
    texts: Sequence[str],
    *,
    model_id: str,
    revision: str,
    tokenizer_revision: str,
    pooling: str,
    max_length: int,
    normalize: bool,
) -> str:
    """Stable content hash identifying an embedding request.

    Includes everything that changes the output: model id + revision, tokenizer
    revision, pooling method, truncation length, normalization, and the exact
    input texts. Any change invalidates the cache.
    """
    h = hashlib.sha256()
    h.update(
        json.dumps(
            {
                "model": model_id,
                "rev": revision,
                "tok_rev": tokenizer_revision,
                "pooling": pooling,
                "max_length": max_length,
                "norm": normalize,
            },
            sort_keys=True,
        ).encode()
    )
    for t in texts:
        h.update(b"\x00")
        h.update(str(t).encode("utf-8"))
    return h.hexdigest()


@dataclass
class DatasetEmbeddings:
    """ID-aligned embedding matrix: ids[i] <-> matrix[i]."""

    ids: list[str]
    matrix: np.ndarray
    meta: dict

    def __post_init__(self):
        self._index = {rid: k for k, rid in enumerate(self.ids)}

    def vector(self, record_id: str) -> np.ndarray:
        return self.matrix[self._index[str(record_id)]]

    def subset(self, record_ids) -> np.ndarray:
        return np.vstack([self.matrix[self._index[str(i)]] for i in record_ids])

    def index_of(self, record_id: str) -> int:
        return self._index[str(record_id)]


@dataclass
class EmbeddingCache:
    directory: str | Path

    def __post_init__(self) -> None:
        self.directory = Path(self.directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, fingerprint: str) -> Path:
        return self.directory / f"{fingerprint}.npz"

    def get(self, fingerprint: str) -> np.ndarray | None:
        p = self._path(fingerprint)
        if p.exists():
            with np.load(p) as data:
                return data["embeddings"]
        return None

    def put(self, fingerprint: str, embeddings: np.ndarray, meta: dict) -> None:
        np.savez(
            self._path(fingerprint),
            embeddings=embeddings,
            meta=json.dumps(meta),
        )


class BGEEmbedder:
    MODEL_ID = "BAAI/bge-small-en-v1.5"
    # Pinned exact commit (verified from the local HF cache refs/main on
    # 2026-11-28). "main" is NOT used so results are reproducible if the repo
    # moves. Pooling for BGE sentence embeddings is CLS (first token).
    PINNED_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
    POOLING = "cls"

    def __init__(
        self,
        model_id: str = MODEL_ID,
        revision: str | None = None,
        tokenizer_revision: str | None = None,
        device: str | None = None,
        normalize: bool = True,
        max_length: int = 256,
        batch_size: int = 32,
    ):
        self.model_id = model_id
        # Default to the pinned commit; caller may override explicitly.
        self.revision = revision or self.PINNED_REVISION
        self.tokenizer_revision = tokenizer_revision or self.revision
        self.pooling = self.POOLING
        self.normalize = normalize
        self.max_length = max_length
        self.batch_size = batch_size
        self._device = device
        self._tok = None
        self._model = None

    # Lazy load so importing the module is cheap and offline-safe.
    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        if self._device is None:
            if torch.backends.mps.is_available():
                self._device = "mps"
            elif torch.cuda.is_available():
                self._device = "cuda"
            else:
                self._device = "cpu"
        self._tok = AutoTokenizer.from_pretrained(
            self.model_id, revision=self.tokenizer_revision
        )
        self._model = AutoModel.from_pretrained(self.model_id, revision=self.revision)
        self._model.to(self._device)
        self._model.eval()

    @property
    def device(self) -> str:
        self._ensure_loaded()
        return self._device  # type: ignore[return-value]

    def metadata(self) -> dict:
        """Everything needed to reproduce an embedding run."""
        return {
            "model": self.model_id,
            "revision": self.revision,
            "tokenizer_revision": self.tokenizer_revision,
            "pooling": self.pooling,
            "max_length": self.max_length,
            "normalize": self.normalize,
            "batch_size": self.batch_size,
        }

    def _fingerprint(self, texts: Sequence[str]) -> str:
        return text_fingerprint(
            texts,
            model_id=self.model_id,
            revision=self.revision,
            tokenizer_revision=self.tokenizer_revision,
            pooling=self.pooling,
            max_length=self.max_length,
            normalize=self.normalize,
        )

    def embed(self, texts: Sequence[str], cache: EmbeddingCache | None = None) -> np.ndarray:
        texts = [str(t) for t in texts]
        fp = self._fingerprint(texts)
        if cache is not None:
            hit = cache.get(fp)
            if hit is not None:
                return hit

        import os
        import sys
        import time as _time

        import torch

        self._ensure_loaded()
        progress = os.environ.get("EMBED_PROGRESS") == "1"
        n_total = len(texts)
        t_start = _time.perf_counter()
        out = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            if progress and (i // self.batch_size) % 20 == 0 and i > 0:
                el = _time.perf_counter() - t_start
                rate = i / el if el > 0 else 0
                print(f"  [embed] {i}/{n_total} rows, {rate:.1f} rows/s", flush=True, file=sys.stderr)
            enc = self._tok(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self._device)
            with torch.no_grad():
                model_out = self._model(**enc)
                # BGE sentence embedding = [CLS] token (first position) — CLS pooling.
                emb = model_out.last_hidden_state[:, 0]
                if self.normalize:
                    emb = torch.nn.functional.normalize(emb, p=2, dim=1)
            out.append(emb.cpu().numpy().astype(np.float32))

        embeddings = np.vstack(out) if out else np.empty((0, 0), dtype=np.float32)
        if cache is not None:
            cache.put(fp, embeddings, self.metadata())
        return embeddings

    def embed_dataset(
        self,
        ids: Sequence[str],
        texts: Sequence[str],
        *,
        cache_dir: str | Path,
        dataset_key: str,
    ) -> "DatasetEmbeddings":
        """Embed a dataset once, ALIGNED TO STABLE RECORD IDS, content-addressed.

        Cache validity requires ALL of: ordered ids match, per-row text hashes
        match, and embedder metadata (model/tokenizer revision, pooling,
        max_length, normalize) matches. Any mismatch => stale => recompute.

        SAFE STORAGE (Step 3A 1.5): stored as .npz with NO pickled objects —
        ids/text-hashes are UTF-8 newline-joined byte blobs, metadata is a JSON
        string. Loaded with allow_pickle=False.
        """
        ids = [str(i) for i in ids]
        texts = [str(t) for t in texts]
        if len(ids) != len(texts):
            raise ValueError("ids and texts length mismatch")

        meta = self.metadata()
        meta_fp = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()[:16]
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        path = cache_dir / f"{dataset_key}__{meta_fp}.npz"

        ids_blob = "\n".join(ids).encode("utf-8")
        text_hashes = [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts]
        th_blob = "\n".join(text_hashes).encode("utf-8")
        meta_blob = json.dumps(meta, sort_keys=True).encode("utf-8")

        if path.exists():
            try:
                with np.load(path, allow_pickle=False) as data:
                    cached_ids = bytes(data["ids_blob"]).decode("utf-8").split("\n") if data["ids_blob"].size else []
                    cached_th = bytes(data["text_hashes_blob"]).decode("utf-8").split("\n") if data["text_hashes_blob"].size else []
                    cached_meta = bytes(data["meta_blob"]).decode("utf-8")
                    emb = data["embeddings"]
                valid = (
                    cached_ids == ids
                    and cached_th == text_hashes
                    and cached_meta == meta_blob.decode("utf-8")
                )
                if valid:
                    return DatasetEmbeddings(ids=ids, matrix=emb, meta=meta)
                # else: stale/incompatible -> refuse to reuse; recompute.
            except Exception:
                pass  # corrupt cache -> recompute

        emb = self.embed(texts, cache=None)
        np.savez(
            path,
            embeddings=emb,
            ids_blob=np.frombuffer(ids_blob, dtype=np.uint8),
            text_hashes_blob=np.frombuffer(th_blob, dtype=np.uint8),
            meta_blob=np.frombuffer(meta_blob, dtype=np.uint8),
        )
        return DatasetEmbeddings(ids=ids, matrix=emb, meta=meta)

    def benchmark_throughput(self, texts: Sequence[str]) -> dict:
        """Embed a SMALL subset and report measured rows/sec. Not full-dataset."""
        import time

        texts = [str(t) for t in texts]
        self._ensure_loaded()
        start = time.perf_counter()
        emb = self.embed(texts, cache=None)
        elapsed = time.perf_counter() - start
        return {
            "model": self.model_id,
            "device": self._device,
            "n_texts": len(texts),
            "embed_dim": int(emb.shape[1]) if emb.ndim == 2 and emb.shape[0] else None,
            "elapsed_s": elapsed,
            "rows_per_sec": (len(texts) / elapsed) if elapsed > 0 else None,
        }

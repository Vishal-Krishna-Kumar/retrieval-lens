"""Open-weight embedding models and a cross-encoder reranker (sentence-transformers, CPU-friendly).

Each model is used the way its authors document: BGE prepends an instruction to queries only,
E5-style models use "query: " / "passage: " prefixes, MiniLM and Granite use raw text.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ModelSpec:
    key: str  # short name used in tables and file names
    hf_id: str
    query_prefix: str = ""
    doc_prefix: str = ""
    params_m: float = 0.0  # parameter count in millions, from the model card


MODELS: dict[str, ModelSpec] = {
    "minilm": ModelSpec("minilm", "sentence-transformers/all-MiniLM-L6-v2", params_m=22.7),
    "bge-small": ModelSpec(
        "bge-small",
        "BAAI/bge-small-en-v1.5",
        query_prefix="Represent this sentence for searching relevant passages: ",
        params_m=33.4,
    ),
    "granite-r2": ModelSpec(
        "granite-r2", "ibm-granite/granite-embedding-small-english-r2", params_m=47.0
    ),
}

RERANKER_ID = "cross-encoder/ms-marco-MiniLM-L6-v2"


class STEncoder:
    """Wraps a SentenceTransformer, with an on-disk cache for document embeddings."""

    def __init__(
        self,
        spec: ModelSpec,
        max_seq_length: int = 256,
        batch_size: int = 32,
        cache_dir: str | Path | None = None,
        model_path: str | None = None,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.spec = spec
        self.name = spec.key
        self.model = SentenceTransformer(model_path or spec.hf_id, device="cpu")
        self.model.max_seq_length = max_seq_length
        self.batch_size = batch_size
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.last_doc_seconds = 0.0

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        emb = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(emb, dtype=np.float32)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode([self.spec.query_prefix + t for t in texts])

    def encode_docs(self, texts: Sequence[str]) -> np.ndarray:
        path = None
        if self.cache_dir is not None:
            digest = hashlib.sha1("\x1f".join(texts).encode("utf-8")).hexdigest()[:16]
            path = self.cache_dir / f"{self.name}-{len(texts)}-{digest}.npy"
            if path.exists():
                self.last_doc_seconds = float("nan")  # cached: no timing available
                return np.load(path)
        t0 = time.perf_counter()
        emb = self._encode([self.spec.doc_prefix + t for t in texts])
        self.last_doc_seconds = time.perf_counter() - t0
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, emb)
            path.with_suffix(".seconds").write_text(f"{self.last_doc_seconds:.3f}")
        return emb


class CrossEncoderReranker:
    """Re-scores the top-n candidates of a first-stage run with a cross-encoder."""

    name = "rerank"

    def __init__(self, model_id: str = RERANKER_ID, max_length: int = 256, batch_size: int = 32):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_id, device="cpu", max_length=max_length)
        self.batch_size = batch_size

    def rerank(
        self, queries: Sequence[str], candidates: Sequence[Sequence[str]], texts: dict[str, str]
    ) -> tuple[list[list[str]], float]:
        t0 = time.perf_counter()
        pairs = [(q, texts[d]) for q, cands in zip(queries, candidates, strict=True) for d in cands]
        scores = np.asarray(
            self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        )
        out: list[list[str]] = []
        pos = 0
        for cands in candidates:
            s = scores[pos : pos + len(cands)]
            pos += len(cands)
            order = np.argsort(-s, kind="stable")
            out.append([cands[i] for i in order])
        return out, time.perf_counter() - t0

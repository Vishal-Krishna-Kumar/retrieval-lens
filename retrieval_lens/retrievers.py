r"""Retrievers: Okapi BM25 (sparse matrix), exact dense search, and Reciprocal Rank Fusion.

BM25 score of document :math:`d` for query :math:`q`:

.. math::
    s(q,d) = \sum_{t \in q} \mathrm{idf}(t)\,
             \frac{f_{t,d}\,(k_1+1)}{f_{t,d} + k_1\left(1-b+b\,\frac{|d|}{\mathrm{avgdl}}\right)},
    \qquad \mathrm{idf}(t) = \ln\!\left(1 + \frac{N - n_t + 0.5}{n_t + 0.5}\right)

Because the per-term weight does not depend on the query, it is precomputed once into a sparse
document-term matrix :math:`W`, and scoring a query is one sparse mat-vec :math:`W\,\mathbf{q}`.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy import sparse

from .text import tokenize


@dataclass
class SearchResult:
    """Ranked results for a batch of queries plus wall-clock timing."""

    ids: list[list[str]]
    scores: list[list[float]]
    seconds: float  # total wall-clock time for the batch (encoding + scoring)

    def run(self, query_ids: Sequence[str]) -> dict[str, list[str]]:
        return dict(zip(query_ids, self.ids, strict=True))


def top_k(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise top-k (descending) of a 2-D score matrix, using argpartition then a sort."""
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    part_scores = np.take_along_axis(scores, part, axis=1)
    order = np.argsort(-part_scores, axis=1, kind="stable")
    idx = np.take_along_axis(part, order, axis=1)
    return idx, np.take_along_axis(scores, idx, axis=1)


class BM25:
    name = "bm25"

    def __init__(self, k1: float = 0.9, b: float = 0.4) -> None:
        # k1=0.9, b=0.4 are the Anserini/Pyserini defaults used for BEIR BM25 baselines.
        self.k1, self.b = k1, b
        self.vocab: dict[str, int] = {}
        self.doc_ids: list[str] = []
        self.W: sparse.csr_matrix | None = None
        self.idf: np.ndarray | None = None

    def index(self, doc_ids: Sequence[str], texts: Sequence[str]) -> BM25:
        self.doc_ids = list(doc_ids)
        rows, cols, vals = [], [], []
        lengths = np.zeros(len(texts))
        for i, text in enumerate(texts):
            counts = Counter(tokenize(text))
            lengths[i] = sum(counts.values())
            for tok, c in counts.items():
                j = self.vocab.setdefault(tok, len(self.vocab))
                rows.append(i)
                cols.append(j)
                vals.append(c)
        tf = sparse.csr_matrix(
            (np.asarray(vals, dtype=np.float64), (rows, cols)),
            shape=(len(texts), len(self.vocab)),
        )
        n_docs = len(texts)
        df = np.bincount(tf.indices, minlength=len(self.vocab))
        self.idf = np.log1p((n_docs - df + 0.5) / (df + 0.5))
        avgdl = lengths.mean() if n_docs else 0.0
        norm = self.k1 * (1 - self.b + self.b * lengths / max(avgdl, 1e-9))
        tf = tf.tocoo()
        weight = tf.data * (self.k1 + 1) / (tf.data + norm[tf.row]) * self.idf[tf.col]
        self.W = sparse.csr_matrix((weight, (tf.row, tf.col)), shape=tf.shape)
        return self

    def query_matrix(self, queries: Sequence[str]) -> sparse.csr_matrix:
        rows, cols = [], []
        for i, q in enumerate(queries):
            for tok in set(tokenize(q)):
                j = self.vocab.get(tok)
                if j is not None:
                    rows.append(i)
                    cols.append(j)
        data = np.ones(len(rows))
        return sparse.csr_matrix((data, (rows, cols)), shape=(len(queries), len(self.vocab)))

    def score(self, queries: Sequence[str]) -> np.ndarray:
        assert self.W is not None, "call index() first"
        return np.asarray((self.query_matrix(queries) @ self.W.T).todense())

    def search(self, queries: Sequence[str], k: int = 100) -> SearchResult:
        t0 = time.perf_counter()
        ids_all: list[list[str]] = []
        sc_all: list[list[float]] = []
        for start in range(0, len(queries), 256):
            idx, sc = top_k(self.score(queries[start : start + 256]), k)
            ids_all += [[self.doc_ids[j] for j in row] for row in idx]
            sc_all += sc.tolist()
        return SearchResult(ids_all, sc_all, time.perf_counter() - t0)


class Encoder(Protocol):
    """Anything that maps text to L2-normalised vectors."""

    name: str

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray: ...

    def encode_docs(self, texts: Sequence[str]) -> np.ndarray: ...


class DenseRetriever:
    """Exact (brute-force) inner-product search over normalised embeddings."""

    def __init__(self, encoder: Encoder) -> None:
        self.encoder = encoder
        self.name = encoder.name
        self.doc_ids: list[str] = []
        self.doc_emb: np.ndarray | None = None
        self.index_seconds = 0.0

    def index(
        self, doc_ids: Sequence[str], texts: Sequence[str], embeddings: np.ndarray | None = None
    ) -> DenseRetriever:
        self.doc_ids = list(doc_ids)
        t0 = time.perf_counter()
        emb = embeddings if embeddings is not None else self.encoder.encode_docs(texts)
        self.index_seconds = time.perf_counter() - t0
        self.doc_emb = np.ascontiguousarray(emb, dtype=np.float32)
        return self

    def search(
        self, queries: Sequence[str], k: int = 100, query_emb: np.ndarray | None = None
    ) -> SearchResult:
        assert self.doc_emb is not None, "call index() first"
        t0 = time.perf_counter()
        q = query_emb if query_emb is not None else self.encoder.encode_queries(queries)
        ids_all: list[list[str]] = []
        sc_all: list[list[float]] = []
        for start in range(0, len(q), 512):
            idx, sc = top_k(q[start : start + 512] @ self.doc_emb.T, k)
            ids_all += [[self.doc_ids[j] for j in row] for row in idx]
            sc_all += sc.tolist()
        return SearchResult(ids_all, sc_all, time.perf_counter() - t0)


def rrf(rankings: Sequence[Sequence[str]], k: int = 60, depth: int = 100) -> list[str]:
    r"""Reciprocal Rank Fusion (Cormack et al., 2009).

    :math:`s(d)=\sum_r 1/(k+\mathrm{rank}_r(d))`, summed over the input rankings.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, d in enumerate(ranking[:depth], start=1):
            scores[d] = scores.get(d, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda d: (-scores[d], d))


def fuse(results: Sequence[SearchResult], k: int = 60, depth: int = 100) -> SearchResult:
    n = len(results[0].ids)
    fused = [rrf([r.ids[i] for r in results], k=k, depth=depth)[:depth] for i in range(n)]
    seconds = sum(r.seconds for r in results)
    return SearchResult(fused, [[1.0 / (i + 1) for i in range(len(f))] for f in fused], seconds)

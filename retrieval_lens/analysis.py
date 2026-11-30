r"""Per-query failure analysis.

The central quantity is **lexical overlap** of a query with its relevant documents:

.. math:: \mathrm{overlap}(q) = \frac{|T(q) \cap \bigcup_{d \in R(q)} T(d)|}{|T(q)|}

where :math:`T(\cdot)` is the set of (stop-word-filtered, lightly stemmed) tokens and
:math:`R(q)` the judged-relevant documents. Low overlap is the *vocabulary-mismatch* regime in
which BM25 cannot match and dense models are expected to help.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .data import Dataset
from .text import tokenize


def lexical_overlap(ds: Dataset) -> dict[str, float]:
    index = {d: i for i, d in enumerate(ds.doc_ids)}
    out: dict[str, float] = {}
    for q, text in ds.queries.items():
        qt = set(tokenize(text))
        if not qt:
            out[q] = 0.0
            continue
        doc_tokens: set[str] = set()
        for d, r in ds.qrels[q].items():
            if r > 0 and d in index:
                doc_tokens |= set(tokenize(ds.doc_text(index[d])))
        out[q] = len(qt & doc_tokens) / len(qt)
    return out


def outcome_categories(
    a: dict[str, dict[str, float]], b: dict[str, dict[str, float]], metric: str = "hit@10"
) -> dict[str, list[str]]:
    """Split queries into both-succeed / only-a / only-b / both-fail by ``metric`` > 0."""
    cats: dict[str, list[str]] = {"both": [], "only_a": [], "only_b": [], "neither": []}
    for q in a:
        sa, sb = a[q][metric] > 0, b[q][metric] > 0
        key = "both" if sa and sb else "only_a" if sa else "only_b" if sb else "neither"
        cats[key].append(q)
    return cats


def binned_means(
    x: Sequence[float], ys: dict[str, Sequence[float]], n_bins: int = 5
) -> dict[str, object]:
    """Mean of each y-series within quantile bins of x (for the vocabulary-mismatch curve)."""
    xa = np.asarray(x, dtype=np.float64)
    edges = np.unique(np.quantile(xa, np.linspace(0, 1, n_bins + 1)))
    which = np.clip(np.searchsorted(edges, xa, side="right") - 1, 0, len(edges) - 2)
    bins = []
    for b in range(len(edges) - 1):
        mask = which == b
        bins.append(
            {
                "lo": float(edges[b]),
                "hi": float(edges[b + 1]),
                "n": int(mask.sum()),
                "means": {
                    k: float(np.asarray(v)[mask].mean()) if mask.any() else None
                    for k, v in ys.items()
                },
            }
        )
    return {"edges": edges.tolist(), "bins": bins}

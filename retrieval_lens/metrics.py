r"""Per-query IR metrics.

All functions return one value per query so they can feed bootstrap intervals and paired tests.

nDCG@k uses linear gain, matching ``trec_eval``/``pytrec_eval`` (what BEIR reports):

.. math::  \mathrm{DCG@k} = \sum_{i=1}^{k} \frac{rel_i}{\log_2(i+1)}, \qquad
           \mathrm{nDCG@k} = \mathrm{DCG@k} / \mathrm{IDCG@k}
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from .data import Qrels

Run = dict[str, list[str]]  # query id -> ranked doc ids (best first)


def clean_run(run: Run, ignore_identical_ids: bool = True) -> Run:
    """Drop documents whose id equals the query id (BEIR convention, matters for ArguAna)."""
    if not ignore_identical_ids:
        return run
    return {q: [d for d in docs if d != q] for q, docs in run.items()}


def dcg(gains: Sequence[float]) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(ranked: Sequence[str], rels: dict[str, int], k: int = 10) -> float:
    gains = [max(rels.get(d, 0), 0) for d in ranked[:k]]
    ideal = sorted((r for r in rels.values() if r > 0), reverse=True)[:k]
    idcg = dcg(ideal)
    return dcg(gains) / idcg if idcg > 0 else 0.0


def recall_at_k(ranked: Sequence[str], rels: dict[str, int], k: int = 100) -> float:
    relevant = {d for d, r in rels.items() if r > 0}
    if not relevant:
        return 0.0
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def mrr_at_k(ranked: Sequence[str], rels: dict[str, int], k: int = 10) -> float:
    for i, d in enumerate(ranked[:k]):
        if rels.get(d, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def per_query(run: Run, qrels: Qrels) -> dict[str, dict[str, float]]:
    """nDCG@10, Recall@100, MRR@10 and Hit@10 for every judged query in ``run``."""
    out: dict[str, dict[str, float]] = {}
    for q, rels in qrels.items():
        ranked = run.get(q, [])
        out[q] = {
            "ndcg@10": ndcg_at_k(ranked, rels, 10),
            "recall@100": recall_at_k(ranked, rels, 100),
            "mrr@10": mrr_at_k(ranked, rels, 10),
            "hit@10": 1.0 if mrr_at_k(ranked, rels, 10) > 0 else 0.0,
        }
    return out


def mean_metrics(pq: dict[str, dict[str, float]]) -> dict[str, float]:
    if not pq:
        return {}
    keys = next(iter(pq.values())).keys()
    return {k: sum(v[k] for v in pq.values()) / len(pq) for k in keys}

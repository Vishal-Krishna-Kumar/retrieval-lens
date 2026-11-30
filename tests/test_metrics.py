import math

import pytest

from retrieval_lens import metrics


def test_ndcg_perfect_and_zero():
    rels = {"a": 2, "b": 1}
    assert metrics.ndcg_at_k(["a", "b", "c"], rels) == pytest.approx(1.0)
    assert metrics.ndcg_at_k(["x", "y"], rels) == 0.0


def test_ndcg_hand_computed():
    # Ranking b, x, a with rels a=2, b=1. DCG = 1/log2(2) + 2/log2(4) = 1 + 1 = 2.
    # IDCG = 2/log2(2) + 1/log2(3).
    expected = 2.0 / (2.0 + 1.0 / math.log2(3))
    assert metrics.ndcg_at_k(["b", "x", "a"], {"a": 2, "b": 1}) == pytest.approx(expected)


def test_ndcg_cutoff():
    assert metrics.ndcg_at_k(["x", "a"], {"a": 1}, k=1) == 0.0


def test_recall_mrr():
    rels = {"a": 1, "b": 1, "c": 0}
    assert metrics.recall_at_k(["a", "c", "z"], rels, k=2) == 0.5
    assert metrics.mrr_at_k(["z", "c", "b"], rels) == pytest.approx(1 / 3)
    assert metrics.mrr_at_k(["z"], rels) == 0.0


def test_clean_run_drops_identical_ids():
    run = {"q1": ["q1", "d2", "d3"]}
    assert metrics.clean_run(run) == {"q1": ["d2", "d3"]}
    assert metrics.clean_run(run, ignore_identical_ids=False) == run


def test_per_query_and_mean():
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
    run = {"q1": ["a"], "q2": ["x", "b"]}
    pq = metrics.per_query(run, qrels)
    assert pq["q1"]["hit@10"] == 1.0
    assert pq["q2"]["mrr@10"] == 0.5
    assert metrics.mean_metrics(pq)["mrr@10"] == pytest.approx(0.75)


def test_missing_query_scores_zero():
    pq = metrics.per_query({}, {"q1": {"a": 1}})
    assert pq["q1"]["ndcg@10"] == 0.0

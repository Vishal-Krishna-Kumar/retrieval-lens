import json

import pytest
from fastapi.testclient import TestClient

from retrieval_lens import analysis, experiment, report
from retrieval_lens.finetune import build_triples

from .conftest import FIXTURE


def test_load_dataset_filters_unjudged(tiny):
    assert set(tiny.queries) == {"q1", "q2", "q3"}  # q4 has no judgements
    assert tiny.qrels["q2"] == {"d3": 2, "d4": 0}
    assert tiny.doc_text(0).startswith("Cats. ")


def test_lexical_overlap(tiny):
    ov = analysis.lexical_overlap(tiny)
    assert ov["q1"] == pytest.approx(1 / 2)  # "animal" missing, "purr" present
    assert 0 <= ov["q3"] <= 1


def test_outcome_categories_and_bins():
    a = {"q1": {"hit@10": 1.0}, "q2": {"hit@10": 0.0}, "q3": {"hit@10": 1.0}}
    b = {"q1": {"hit@10": 1.0}, "q2": {"hit@10": 1.0}, "q3": {"hit@10": 0.0}}
    cats = analysis.outcome_categories(a, b)
    assert cats == {"both": ["q1"], "only_a": ["q3"], "only_b": ["q2"], "neither": []}
    out = analysis.binned_means([0.1, 0.5, 0.9, 0.95], {"m": [0, 1, 1, 1]}, n_bins=2)
    assert sum(b["n"] for b in out["bins"]) == 4


def test_build_triples(tiny):
    triples = build_triples(tiny, use_hard_negatives=True)
    assert len(triples) == 4  # q1:d1, q2:d3, q3:d3, q3:d4
    for q, pos, neg in triples:
        assert tiny.qrels[q][tiny.doc_ids[pos]] > 0
        if neg >= 0:
            assert tiny.qrels[q].get(tiny.doc_ids[neg], 0) == 0


def test_run_dataset_end_to_end(tiny, hash_encoder, tmp_path):
    res = experiment.run_dataset(tiny, [hash_encoder], umap_docs=0, log=lambda s: None)
    names = [r["method"] for r in res["summary"]]
    assert names == ["bm25", "hash", "hybrid:hash"]
    for row in res["summary"]:
        c = row["ndcg@10"]
        assert 0 <= c["lo"] <= c["mean"] <= c["hi"] <= 1
    assert len(res["significance"]) == 3
    assert set(res["queries"]) == {"q1", "q2", "q3"}
    assert "hash" in res["geometry"]
    experiment.save(res, tmp_path / "results" / "tiny.json")
    md = report.write_report(tmp_path / "results", tmp_path / "docs")
    assert "| bm25 |" in md
    index = json.loads((tmp_path / "docs" / "data" / "index.json").read_text())
    assert index[0]["dataset"] == "tiny"


def test_api(tmp_path, monkeypatch, tiny, hash_encoder):
    res = experiment.run_dataset(tiny, [hash_encoder], umap_docs=0, log=lambda s: None)
    experiment.save(res, tmp_path / "tiny.json")
    monkeypatch.setenv("RL_RESULTS_DIR", str(tmp_path))
    monkeypatch.setenv("RL_DATA_DIR", str(FIXTURE.parent))
    from retrieval_lens.api import _bm25, _dataset, app

    _dataset.cache_clear()
    _bm25.cache_clear()
    client = TestClient(app)
    assert client.get("/api/health").json()["status"] == "ok"
    assert client.get("/api/datasets").json() == ["tiny"]
    assert client.get("/api/results/tiny").json()["n_queries"] == 3
    assert client.get("/api/results/nope").status_code == 404
    hits = client.get("/api/search", params={"dataset": "tiny", "q": "purr"}).json()
    assert hits[0]["doc_id"] == "d1"
    ev = client.post("/api/evaluate", json={"dataset": "tiny", "run": {"q1": ["d1"]}}).json()
    assert ev["mean"]["ndcg@10"] == pytest.approx(1.0)
    assert (
        client.post("/api/evaluate", json={"dataset": "tiny", "run": {"zz": []}}).status_code == 400
    )


def test_save_replaces_nan(tmp_path):
    experiment.save(
        {"a": float("nan"), "b": [1.0, float("inf")], "c": {"d": 2.0}}, tmp_path / "x.json"
    )
    assert json.loads((tmp_path / "x.json").read_text()) == {
        "a": None,
        "b": [1.0, None],
        "c": {"d": 2.0},
    }


def test_slim_keeps_numbers():
    r = {
        "summary": [1],
        "queries": {"q": {"text": "x" * 900, "m": {"a": [1]}}},
        "docs": {"d": {"t": "t" * 300, "x": "y" * 900}},
    }
    s = report.slim(r)
    assert s["summary"] == [1] and s["queries"]["q"]["m"] == {"a": [1]}
    assert len(s["queries"]["q"]["text"]) == 400 and len(s["docs"]["d"]["x"]) == 240

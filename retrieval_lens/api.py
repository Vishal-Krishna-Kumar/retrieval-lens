"""FastAPI service: serves the dashboard, the experiment results and live BM25 search.

Endpoints
---------
GET  /api/health                     liveness
GET  /api/datasets                   datasets with results
GET  /api/results/{dataset}          full experiment JSON
GET  /api/search?dataset=&q=&k=      live BM25 search (index built lazily, cached in memory)
POST /api/evaluate                   score a submitted run against a dataset's qrels
GET  /                               static dashboard (docs/)
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import __version__, metrics
from .data import Dataset, load_dataset
from .retrievers import BM25


def _results_dir() -> Path:
    return Path(os.environ.get("RL_RESULTS_DIR", "results"))


def _data_dir() -> Path:
    return Path(os.environ.get("RL_DATA_DIR", "data"))


def _docs_dir() -> Path:
    return Path(os.environ.get("RL_DOCS_DIR", Path(__file__).resolve().parent.parent / "docs"))


app = FastAPI(title="retrieval-lens", version=__version__)


@lru_cache(maxsize=8)
def _dataset(name: str) -> Dataset:
    path = _data_dir() / name
    if not (path / "corpus.jsonl").exists():
        raise HTTPException(404, f"dataset {name!r} not found under {_data_dir()}")
    return load_dataset(path, name=name)


@lru_cache(maxsize=8)
def _bm25(name: str) -> BM25:
    ds = _dataset(name)
    return BM25().index(ds.doc_ids, ds.full_texts())


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.get("/api/datasets")
def datasets() -> list[str]:
    return sorted(p.stem for p in _results_dir().glob("*.json") if p.stem != "index")


@app.get("/api/results/{name}")
def results(name: str) -> dict:
    if "/" in name or "\\" in name or name.startswith("."):
        raise HTTPException(400, "bad dataset name")
    path = _results_dir() / f"{name}.json"
    if not path.exists():
        raise HTTPException(404, f"no results for {name!r}")
    return json.loads(path.read_text(encoding="utf-8"))


class Hit(BaseModel):
    doc_id: str
    score: float
    title: str
    text: str


@app.get("/api/search")
def search(
    dataset: str, q: str = Query(min_length=1, max_length=1000), k: int = Query(10, ge=1, le=100)
) -> list[Hit]:
    ds = _dataset(dataset)
    res = _bm25(dataset).search([q], k=k)
    pos = {d: i for i, d in enumerate(ds.doc_ids)}
    return [
        Hit(doc_id=d, score=float(s), title=ds.doc_titles[pos[d]], text=ds.doc_texts[pos[d]][:500])
        for d, s in zip(res.ids[0], res.scores[0], strict=True)
        if s > 0
    ]


class EvalRequest(BaseModel):
    dataset: str
    run: dict[str, list[str]]


@app.post("/api/evaluate")
def evaluate(req: EvalRequest) -> dict:
    ds = _dataset(req.dataset)
    qrels = {q: ds.qrels[q] for q in req.run if q in ds.qrels}
    if not qrels:
        raise HTTPException(400, "run contains no judged query ids")
    pq = metrics.per_query(metrics.clean_run(req.run), qrels)
    return {"n_queries": len(pq), "mean": metrics.mean_metrics(pq)}


if _docs_dir().exists():  # pragma: no branch
    app.mount("/", StaticFiles(directory=_docs_dir(), html=True), name="dashboard")

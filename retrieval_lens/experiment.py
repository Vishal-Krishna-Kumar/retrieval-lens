"""End-to-end experiment for one dataset: run every method, score it, test it, explain it.

Output is a single JSON document that the dashboard and the README tables are built from.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import analysis, geometry, metrics, stats
from .data import Dataset
from .retrievers import BM25, DenseRetriever, SearchResult, fuse

TOP_EXPORT = 10  # how many results per query are exported for the explorer


@dataclass
class MethodResult:
    name: str
    family: str  # lexical | dense | hybrid | rerank | finetuned
    run: dict[str, list[str]]
    batch_seconds: float
    index_seconds: float | None = None
    index_mb: float | None = None
    latency_ms: dict[str, float] = field(default_factory=dict)
    params_m: float | None = None


def single_query_latency(
    fn: Callable[[str], object], queries: Sequence[str], n: int = 50
) -> dict[str, float]:
    """Wall-clock latency of answering queries one at a time (after one warm-up call)."""
    sample = list(queries[:n])
    if not sample:
        return {}
    fn(sample[0])
    times = []
    for q in sample:
        t0 = time.perf_counter()
        fn(q)
        times.append((time.perf_counter() - t0) * 1000)
    arr = np.asarray(times)
    return {
        "p50": float(np.median(arr)),
        "p95": float(np.quantile(arr, 0.95)),
        "mean": float(arr.mean()),
        "n": len(sample),
    }


def _searcher(retriever: BM25 | DenseRetriever) -> Callable[[str], object]:
    def one(q: str) -> object:
        return retriever.search([q], k=100)

    return one


def _umap(doc_emb: np.ndarray, q_emb: np.ndarray, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    import umap

    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=seed)
    docs2d = reducer.fit_transform(doc_emb)
    return np.asarray(docs2d), np.asarray(reducer.transform(q_emb))


def run_dataset(
    ds: Dataset,
    encoders: Sequence[object],
    reranker: object | None = None,
    rerank_from: Sequence[str] = ("bm25",),
    rerank_depth: int = 100,
    finetuned: Sequence[object] = (),
    umap_docs: int = 6000,
    seed: int = 0,
    log: Callable[[str], None] = print,
) -> dict:
    qids = ds.query_ids
    qtexts = [ds.queries[q] for q in qids]
    texts = ds.full_texts()
    methods: dict[str, MethodResult] = {}
    raw: dict[str, SearchResult] = {}

    # --- lexical -------------------------------------------------------------------------------
    t0 = time.perf_counter()
    bm25 = BM25().index(ds.doc_ids, texts)
    bm25_index_s = time.perf_counter() - t0
    res = bm25.search(qtexts, k=100)
    raw["bm25"] = res
    assert bm25.W is not None
    methods["bm25"] = MethodResult(
        "bm25",
        "lexical",
        res.run(qids),
        res.seconds,
        bm25_index_s,
        (bm25.W.data.nbytes + bm25.W.indices.nbytes + bm25.W.indptr.nbytes) / 2**20,
        single_query_latency(_searcher(bm25), qtexts),
    )
    log(f"[{ds.name}] bm25 done ({res.seconds:.1f}s)")

    # --- dense + hybrid -----------------------------------------------------------------------
    geom: dict[str, dict] = {}
    projections: dict[str, dict] = {}
    umap_inputs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    rng = np.random.default_rng(seed)
    relevant_docs = {d for rels in ds.qrels.values() for d, r in rels.items() if r > 0}
    doc_pos = {d: i for i, d in enumerate(ds.doc_ids)}
    rel_idx = sorted(doc_pos[d] for d in relevant_docs if d in doc_pos)
    others = np.setdiff1d(np.arange(len(ds.doc_ids)), rel_idx)
    n_extra = max(0, min(len(others), umap_docs - len(rel_idx)))
    umap_idx = np.sort(np.concatenate([rel_idx, rng.choice(others, n_extra, replace=False)]))

    for enc in list(encoders) + list(finetuned):
        name = enc.name  # type: ignore[attr-defined]
        family = "finetuned" if enc in finetuned else "dense"
        dense = DenseRetriever(enc).index(ds.doc_ids, texts)  # type: ignore[arg-type]
        index_s = getattr(enc, "last_doc_seconds", dense.index_seconds)
        cache = getattr(enc, "cache_dir", None)
        if np.isnan(index_s) and cache is not None:  # embeddings came from cache: reuse timing
            files = sorted(Path(cache).glob(f"{name}-{len(texts)}-*.seconds"))
            index_s = float(files[-1].read_text()) if files else None
        q_emb = enc.encode_queries(qtexts)  # type: ignore[attr-defined]
        res = dense.search(qtexts, k=100, query_emb=q_emb)
        raw[name] = res
        assert dense.doc_emb is not None
        methods[name] = MethodResult(
            name,
            family,
            res.run(qids),
            res.seconds,
            index_s,
            dense.doc_emb.nbytes / 2**20,
            single_query_latency(_searcher(dense), qtexts),
            getattr(getattr(enc, "spec", None), "params_m", None),
        )
        emb = dense.doc_emb
        cum = geometry.explained_variance(emb)
        geom[name] = {
            "anisotropy": geometry.anisotropy(emb, seed=seed),
            "effective_rank": geometry.effective_rank(emb),
            "dim": int(emb.shape[1]),
            "pcs_for_90pct": int(np.searchsorted(cum, 0.9) + 1),
            "explained_variance": cum[:64].round(4).tolist(),
            "cosine_hist": geometry.cosine_histogram(emb, seed=seed),
        }
        if umap_docs:
            umap_inputs[name] = (emb[umap_idx], q_emb)
        hy = fuse([raw["bm25"], res])
        hname = f"hybrid:{name}"
        raw[hname] = hy
        methods[hname] = MethodResult(
            hname, "hybrid" if family == "dense" else "finetuned", hy.run(qids), hy.seconds
        )
        log(f"[{ds.name}] {name} done (index {index_s}s, search {res.seconds:.1f}s)")

    # --- cross-encoder reranking -------------------------------------------------------------
    if reranker is not None:
        doc_text = dict(zip(ds.doc_ids, texts, strict=True))
        for src in rerank_from:
            cands = [ids[:rerank_depth] for ids in raw[src].ids]
            reranked, secs = reranker.rerank(qtexts, cands, doc_text)  # type: ignore[attr-defined]
            name = f"rerank:{src}"
            first_stage = dict(
                zip(qtexts, (ids[:rerank_depth] for ids in raw[src].ids), strict=False)
            )

            def rerank_one(q: str, fs: dict[str, list[str]] = first_stage) -> object:
                return reranker.rerank([q], [fs[q]], doc_text)  # type: ignore[attr-defined]

            # Reranker latency excludes the first stage, which is reported on its own row.
            lat = single_query_latency(rerank_one, qtexts, n=20)
            methods[name] = MethodResult(
                name,
                "rerank",
                dict(zip(qids, reranked, strict=True)),
                raw[src].seconds + secs,
                latency_ms=lat,
            )
            log(f"[{ds.name}] {name} done ({secs:.1f}s)")

    # --- UMAP projections ------------------------------------------------------------------------
    # Run only after every timing above: UMAP starts numba worker threads that stay alive and
    # compete with PyTorch for the CPU, which would inflate any latency measured afterwards.
    for name, (doc_emb, q_emb) in umap_inputs.items():
        d2, q2 = _umap(doc_emb, q_emb, seed=42)
        projections[name] = {
            "doc_ids": [ds.doc_ids[i] for i in umap_idx],
            "docs": d2.round(3).tolist(),
            "queries": q2.round(3).tolist(),
        }
    if umap_inputs:
        log(f"[{ds.name}] umap done")

    # --- scoring, intervals, significance ------------------------------------------------------
    pq = {m: metrics.per_query(metrics.clean_run(r.run), ds.qrels) for m, r in methods.items()}
    names = list(methods)
    summary = []
    for m in names:
        row: dict[str, object] = {
            "method": m,
            "family": methods[m].family,
            "params_m": methods[m].params_m,
            "index_seconds": methods[m].index_seconds,
            "index_mb": methods[m].index_mb,
            "batch_ms_per_query": 1000 * methods[m].batch_seconds / len(qids),
            "latency_ms": methods[m].latency_ms,
        }
        for k in ("ndcg@10", "recall@100", "mrr@10", "hit@10"):
            mean, lo, hi = stats.bootstrap_ci([pq[m][q][k] for q in qids], seed=seed)
            row[k] = {"mean": mean, "lo": lo, "hi": hi}
        summary.append(row)

    pairs, pvals = [], []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            diff, p = stats.paired_randomization_test(
                [pq[a][q]["ndcg@10"] for q in qids], [pq[b][q]["ndcg@10"] for q in qids], seed=seed
            )
            pairs.append({"a": a, "b": b, "diff": diff, "p": p})
            pvals.append(p)
    for pair, adj in zip(pairs, stats.holm(pvals), strict=True):
        pair["p_holm"] = adj

    # --- failure analysis ------------------------------------------------------------------------
    overlap = analysis.lexical_overlap(ds)
    qlen = {q: len(ds.queries[q].split()) for q in qids}
    best_dense = max(
        (m for m in names if methods[m].family == "dense"),
        key=lambda m: np.mean([pq[m][q]["ndcg@10"] for q in qids]),
        default=None,
    )
    fail: dict[str, object] = {"best_dense": best_dense}
    if best_dense:
        delta = [pq[best_dense][q]["ndcg@10"] - pq["bm25"][q]["ndcg@10"] for q in qids]
        fail["spearman_overlap_vs_delta"] = stats.spearman([overlap[q] for q in qids], delta)
        fail["spearman_qlen_vs_delta"] = stats.spearman([qlen[q] for q in qids], delta)
        cats = analysis.outcome_categories(pq["bm25"], pq[best_dense])
        fail["categories"] = {k: len(v) for k, v in cats.items()}
        fail["overlap_bins"] = analysis.binned_means(
            [overlap[q] for q in qids],
            {m: [pq[m][q]["ndcg@10"] for q in qids] for m in names},
        )

    # --- export for the explorer -----------------------------------------------------------------
    shown = {d for r in methods.values() for ids in r.run.values() for d in ids[:TOP_EXPORT]}
    shown |= relevant_docs
    for proj in projections.values():
        shown |= set(proj["doc_ids"])
    docs = {
        d: {"t": ds.doc_titles[doc_pos[d]][:160], "x": ds.doc_texts[doc_pos[d]][:320]}
        for d in sorted(shown)
        if d in doc_pos
    }
    queries = {
        q: {
            "text": ds.queries[q],
            "overlap": round(overlap[q], 4),
            "len": qlen[q],
            "rel": {d: r for d, r in ds.qrels[q].items() if r > 0},
            "m": {
                m: [round(pq[m][q][k], 4) for k in ("ndcg@10", "recall@100", "mrr@10")]
                for m in names
            },
            "top": {
                m: [d for d in metrics.clean_run(methods[m].run)[q][:TOP_EXPORT]] for m in names
            },
        }
        for q in qids
    }
    return {
        "dataset": ds.name,
        "n_docs": len(ds.doc_ids),
        "n_queries": len(qids),
        "query_ids": qids,
        "summary": summary,
        "significance": pairs,
        "geometry": geom,
        "projection": projections,
        "failure": fail,
        "queries": queries,
        "docs": docs,
    }


def finite(obj: object) -> object:
    """Replace NaN/inf with None recursively: browsers reject NaN in JSON."""
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: finite(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [finite(v) for v in obj]
    return obj


def save(result: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(finite(result), separators=(",", ":"), allow_nan=False)
    path.write_text(text, encoding="utf-8")

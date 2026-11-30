"""Fast end-to-end check of the heavy code paths on a small slice of SciFact.

Runs fine-tuning (a few steps), dense retrieval, fusion, reranking, UMAP and export, so a bug
surfaces in minutes instead of after an hour of encoding. The numbers it prints are not results.
"""

from __future__ import annotations

import random
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

from retrieval_lens.data import Dataset, load_dataset
from retrieval_lens.encoders import MODELS, CrossEncoderReranker, STEncoder
from retrieval_lens.experiment import run_dataset
from retrieval_lens.finetune import FinetuneConfig, finetune


def shrink(ds: Dataset, n_queries: int, n_docs: int) -> Dataset:
    qids = ds.query_ids[:n_queries]
    keep = {d for q in qids for d in ds.qrels[q]}
    keep |= set(random.Random(0).sample(ds.doc_ids, n_docs))
    idx = [i for i, d in enumerate(ds.doc_ids) if d in keep]
    return Dataset(
        ds.name,
        [ds.doc_ids[i] for i in idx],
        [ds.doc_texts[i] for i in idx],
        [ds.doc_titles[i] for i in idx],
        {q: ds.queries[q] for q in qids},
        {q: ds.qrels[q] for q in qids},
    )


def main(data_dir: str = "data/scifact") -> None:
    tmp = Path(tempfile.mkdtemp())
    train = shrink(load_dataset(data_dir, split="train"), 16, 50)
    finetune(train, tmp / "ft", FinetuneConfig(epochs=1, batch_size=8, max_pairs=16))
    test = shrink(load_dataset(data_dir), 12, 150)
    encoders = [STEncoder(MODELS[k]) for k in MODELS]
    ft = [STEncoder(replace(MODELS["minilm"], key="minilm-ft"), model_path=str(tmp / "ft"))]
    res = run_dataset(
        test, encoders, CrossEncoderReranker(), rerank_depth=20, finetuned=ft, umap_docs=200
    )
    for row in res["summary"]:
        print(f"{row['method']:<22} nDCG@10 {row['ndcg@10']['mean']:.3f}")
    assert len(res["summary"]) == 1 + 2 * (len(MODELS) + 1) + 1
    assert set(res["projection"]) == set(MODELS) | {"minilm-ft"}
    print("smoke ok")


if __name__ == "__main__":
    main(*sys.argv[1:])

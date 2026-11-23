"""Loading BEIR-format datasets (corpus.jsonl, queries.jsonl, qrels/<split>.tsv)."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

# Datasets used in the study. All are mirrored on the Hugging Face Hub under mteb/<name>.
DATASETS: dict[str, tuple[str, ...]] = {
    "scifact": ("test", "train"),
    "nfcorpus": ("test",),
    "arguana": ("test",),
    "fiqa": ("test", "train"),
}

Qrels = dict[str, dict[str, int]]


@dataclass
class Dataset:
    """A retrieval test collection.

    ``qrels`` maps query id -> {doc id: graded relevance}. Only queries that have at least one
    relevant document (relevance > 0) in the selected split are kept in ``queries``.
    """

    name: str
    doc_ids: list[str]
    doc_texts: list[str]
    doc_titles: list[str]
    queries: dict[str, str]
    qrels: Qrels
    split: str = "test"
    meta: dict[str, str] = field(default_factory=dict)

    @property
    def query_ids(self) -> list[str]:
        return list(self.queries)

    def doc_text(self, i: int) -> str:
        """Title and body joined, which is what every retriever indexes."""
        title = self.doc_titles[i]
        return f"{title}. {self.doc_texts[i]}" if title else self.doc_texts[i]

    def full_texts(self) -> list[str]:
        return [self.doc_text(i) for i in range(len(self.doc_ids))]


def _read_jsonl(path: Path) -> Iterable[dict]:
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_qrels(path: Path) -> Qrels:
    qrels: Qrels = {}
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh, delimiter="\t")
        for row in reader:
            if not row or row[0] in ("query-id", "query_id"):
                continue
            qid, did, rel = row[0], row[1], int(float(row[2]))
            qrels.setdefault(qid, {})[did] = rel
    return qrels


def load_dataset(root: str | Path, split: str = "test", name: str | None = None) -> Dataset:
    """Load a BEIR-format directory."""
    root = Path(root)
    doc_ids: list[str] = []
    texts: list[str] = []
    titles: list[str] = []
    for d in _read_jsonl(root / "corpus.jsonl"):
        doc_ids.append(str(d["_id"]))
        texts.append(d.get("text", "") or "")
        titles.append(d.get("title", "") or "")
    all_queries = {str(q["_id"]): q["text"] for q in _read_jsonl(root / "queries.jsonl")}
    qrels = read_qrels(root / "qrels" / f"{split}.tsv")
    qrels = {q: rels for q, rels in qrels.items() if q in all_queries and max(rels.values()) > 0}
    queries = {q: all_queries[q] for q in qrels}
    return Dataset(
        name=name or root.name,
        doc_ids=doc_ids,
        doc_texts=texts,
        doc_titles=titles,
        queries=queries,
        qrels=qrels,
        split=split,
    )


def download(name: str, data_dir: str | Path = "data") -> Path:  # pragma: no cover - network
    """Fetch a BEIR dataset from the Hugging Face Hub mirror (mteb/<name>)."""
    from huggingface_hub import hf_hub_download

    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose from {sorted(DATASETS)}")
    dest = Path(data_dir) / name
    files = ["corpus.jsonl", "queries.jsonl"] + [f"qrels/{s}.tsv" for s in DATASETS[name]]
    for f in files:
        hf_hub_download(f"mteb/{name}", f, repo_type="dataset", local_dir=str(dest))
    return dest

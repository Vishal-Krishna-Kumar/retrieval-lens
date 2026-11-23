"""Turn results/*.json into the dashboard data folder and a Markdown results table."""

from __future__ import annotations

import json
from pathlib import Path

from .experiment import finite, save

ORDER = ["scifact", "nfcorpus", "arguana", "fiqa"]


def _fmt(cell: dict) -> str:
    return f"{cell['mean']:.3f}"


def load_results(results_dir: str | Path) -> dict[str, dict]:
    files = sorted(Path(results_dir).glob("*.json"))
    res = {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in files}
    return dict(sorted(res.items(), key=lambda kv: ORDER.index(kv[0]) if kv[0] in ORDER else 99))


def markdown_tables(results: dict[str, dict]) -> str:
    if not results:
        return "No results yet. Run `retrieval-lens run` first.\n"
    methods: list[str] = []
    for r in results.values():
        for row in r["summary"]:
            if row["method"] not in methods:
                methods.append(row["method"])
    lines = ["### nDCG@10 (95% bootstrap CI half-width in brackets)", ""]
    lines.append("| Method | " + " | ".join(results) + " |")
    lines.append("|---|" + "---|" * len(results))
    for m in methods:
        cells = []
        for r in results.values():
            row = next((x for x in r["summary"] if x["method"] == m), None)
            if row is None:
                cells.append("–")
            else:
                c = row["ndcg@10"]
                cells.append(f"{c['mean']:.3f} (±{(c['hi'] - c['lo']) / 2:.3f})")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "### Recall@100",
        "",
        "| Method | " + " | ".join(results) + " |",
        "|---|" + "---|" * len(results),
    ]
    for m in methods:
        cells = []
        for r in results.values():
            row = next((x for x in r["summary"] if x["method"] == m), None)
            cells.append(_fmt(row["recall@100"]) if row else "–")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_report(results_dir: str | Path, docs_dir: str | Path) -> str:
    results = load_results(results_dir)
    data_dir = Path(docs_dir) / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for name, r in results.items():
        save(r, data_dir / f"{name}.json")
        index.append(
            {
                "dataset": name,
                "n_docs": r["n_docs"],
                "n_queries": r["n_queries"],
                "summary": r["summary"],
            }
        )
    (data_dir / "index.json").write_text(
        json.dumps(finite(index), separators=(",", ":"), allow_nan=False), "utf-8"
    )
    md = markdown_tables(results)
    (Path(results_dir) / "RESULTS.md").write_text(md, encoding="utf-8")
    return md

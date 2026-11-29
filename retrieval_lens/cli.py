"""Command line: download, finetune, run, report, serve."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .data import DATASETS, download, load_dataset


def _cmd_download(args: argparse.Namespace) -> None:  # pragma: no cover - network
    for name in args.datasets:
        print("downloaded", download(name, args.data_dir))


def _cmd_finetune(args: argparse.Namespace) -> None:  # pragma: no cover - heavy
    from .finetune import FinetuneConfig, finetune

    train = load_dataset(Path(args.data_dir) / args.dataset, split="train")
    cfg = FinetuneConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_pairs=args.max_pairs,
        hard_negatives=not args.no_hard_negatives,
    )
    out = Path(args.models_dir) / f"minilm-ft-{args.dataset}"
    log = finetune(train, out, cfg)
    print(f"saved {out} ({log['n_triples']} triples, {log['train_seconds']:.0f}s)")


def _environment() -> dict[str, object]:  # pragma: no cover
    import platform

    import torch

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "device": "cpu",
        "github_run": os.environ.get("GITHUB_RUN_ID"),
        "github_sha": os.environ.get("GITHUB_SHA"),
    }


def _encoders(name: str, args: argparse.Namespace, models: list[str]) -> tuple[list, list, Path]:
    """Pre-trained encoders for ``models`` plus the fine-tuned MiniLM if one exists."""
    from dataclasses import replace

    from .encoders import MODELS, STEncoder

    cache = Path(args.cache_dir)
    encs = [STEncoder(MODELS[m], cache_dir=cache) for m in models if m in MODELS]
    ft = []
    ft_path = Path(args.models_dir) / f"minilm-ft-{name}"
    if ft_path.exists() and ("minilm-ft" in models or args.cmd == "run"):
        ft.append(
            STEncoder(
                replace(MODELS["minilm"], key="minilm-ft"),
                cache_dir=cache,
                model_path=str(ft_path),
            )
        )
    return encs, ft, ft_path


def _cmd_embed(args: argparse.Namespace) -> None:  # pragma: no cover - heavy
    """Encode a corpus into the embedding cache, so big corpora can be split across jobs."""
    ds = load_dataset(Path(args.data_dir) / args.dataset, split="test")
    encs, ft, _ = _encoders(args.dataset, args, args.models)
    for enc in encs + ft:
        enc.encode_docs(ds.full_texts())
        print(f"[{args.dataset}] cached {enc.name} ({enc.last_doc_seconds:.1f}s)", flush=True)


def _cmd_run(args: argparse.Namespace) -> None:  # pragma: no cover - heavy
    from .encoders import CrossEncoderReranker
    from .experiment import run_dataset, save

    for name in args.datasets:
        ds = load_dataset(Path(args.data_dir) / name, split="test")
        encs, ft, ft_path = _encoders(name, args, args.models)
        rr = CrossEncoderReranker() if args.rerank_depth > 0 else None
        res = run_dataset(
            ds,
            encs,
            rr,
            rerank_from=args.rerank_from,
            rerank_depth=args.rerank_depth,
            finetuned=ft,
            umap_docs=args.umap_docs,
        )
        if ft:
            res["finetune_log"] = json.loads((ft_path / "train_log.json").read_text())
        res["env"] = _environment()
        save(res, Path(args.out_dir) / f"{name}.json")
        print("wrote", Path(args.out_dir) / f"{name}.json")


def _cmd_report(args: argparse.Namespace) -> None:
    from .report import write_report

    print(write_report(args.out_dir, args.docs_dir))


def _cmd_serve(args: argparse.Namespace) -> None:  # pragma: no cover
    import uvicorn

    os.environ.setdefault("RL_RESULTS_DIR", args.out_dir)
    os.environ.setdefault("RL_DATA_DIR", args.data_dir)
    uvicorn.run("retrieval_lens.api:app", host=args.host, port=args.port)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="retrieval-lens")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--models-dir", default="models")
    p.add_argument("--cache-dir", default=".cache/embeddings")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("download", help="fetch BEIR datasets from the Hugging Face Hub")
    d.add_argument("datasets", nargs="*", default=list(DATASETS))
    d.set_defaults(func=_cmd_download)

    f = sub.add_parser("finetune", help="contrastive fine-tuning of MiniLM on a train split")
    f.add_argument("dataset")
    f.add_argument("--epochs", type=int, default=2)
    f.add_argument("--batch-size", type=int, default=32)
    f.add_argument("--lr", type=float, default=3e-5)
    f.add_argument("--max-pairs", type=int, default=None)
    f.add_argument("--no-hard-negatives", action="store_true")
    f.set_defaults(func=_cmd_finetune)

    e = sub.add_parser("embed", help="encode one corpus into the embedding cache")
    e.add_argument("dataset")
    e.add_argument("--models", nargs="*", default=["minilm", "bge-small", "granite-r2"])
    e.set_defaults(func=_cmd_embed)

    r = sub.add_parser("run", help="evaluate every method on the test split")
    r.add_argument("datasets", nargs="*", default=list(DATASETS))
    r.add_argument("--models", nargs="*", default=["minilm", "bge-small", "granite-r2"])
    r.add_argument("--rerank-from", nargs="*", default=["bm25"])
    r.add_argument("--rerank-depth", type=int, default=100)
    r.add_argument("--umap-docs", type=int, default=6000)
    r.set_defaults(func=_cmd_run)

    rep = sub.add_parser("report", help="write docs/data and results/RESULTS.md")
    rep.add_argument("--docs-dir", default="docs")
    rep.set_defaults(func=_cmd_report)

    s = sub.add_parser("serve", help="dashboard + JSON API + live BM25 search")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=_cmd_serve)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":  # pragma: no cover
    main()

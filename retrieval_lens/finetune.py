r"""Contrastive fine-tuning of a bi-encoder with in-batch and BM25-mined hard negatives.

For a batch of :math:`B` (query, positive, hard-negative) triples with normalised embeddings
:math:`q_i, p_i, n_i`, the InfoNCE loss is

.. math::
    \mathcal{L} = -\frac1B \sum_{i=1}^{B}
      \log \frac{\exp(q_i^\top p_i/\tau)}
                {\sum_{j=1}^{B} \exp(q_i^\top p_j/\tau) + \sum_{j=1}^{B}\exp(q_i^\top n_j/\tau)}

Every other document in the batch acts as a negative for free. Documents that are judged
relevant to :math:`q_i` but sit in another row are masked out so they are not punished as
false negatives. The training loop is written out explicitly (no ``fit`` helper) so every step
is visible.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .data import Dataset
from .retrievers import BM25


@dataclass
class FinetuneConfig:
    base_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    epochs: int = 2
    batch_size: int = 32
    lr: float = 3e-5
    warmup_frac: float = 0.1
    temperature: float = 0.05
    max_seq_length: int = 256
    hard_negatives: bool = True
    max_pairs: int | None = None
    seed: int = 13


def build_triples(
    train: Dataset, use_hard_negatives: bool = True, seed: int = 13, max_pairs: int | None = None
) -> list[tuple[str, int, int]]:
    """(query id, positive doc index, hard-negative doc index or -1)."""
    index = {d: i for i, d in enumerate(train.doc_ids)}
    qids = train.query_ids
    negs: dict[str, int] = {}
    if use_hard_negatives:
        bm25 = BM25().index(train.doc_ids, train.full_texts())
        res = bm25.search([train.queries[q] for q in qids], k=30)
        for q, ranked in zip(qids, res.ids, strict=True):
            pos = {d for d, r in train.qrels[q].items() if r > 0}
            cand = [d for d in ranked if d not in pos and d != q]
            # Skip the very top hit: it is the most likely unjudged positive.
            negs[q] = index[cand[1]] if len(cand) > 1 else -1
    triples = [
        (q, index[d], negs.get(q, -1))
        for q in qids
        for d, r in train.qrels[q].items()
        if r > 0 and d in index
    ]
    rng = random.Random(seed)
    rng.shuffle(triples)
    return triples[:max_pairs] if max_pairs else triples


def finetune(train: Dataset, out_dir: str | Path, cfg: FinetuneConfig) -> dict:  # pragma: no cover
    """Fine-tune ``cfg.base_model`` on ``train`` and save it to ``out_dir``. Returns a log dict."""
    import torch
    import torch.nn.functional as F
    from sentence_transformers import SentenceTransformer

    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)

    model = SentenceTransformer(cfg.base_model, device="cpu")
    model.max_seq_length = cfg.max_seq_length
    texts = train.full_texts()
    triples = build_triples(train, cfg.hard_negatives, cfg.seed, cfg.max_pairs)
    positives = {q: {d for d, r in rels.items() if r > 0} for q, rels in train.qrels.items()}

    steps_per_epoch = math.ceil(len(triples) / cfg.batch_size)
    total = steps_per_epoch * cfg.epochs
    warmup = max(1, int(cfg.warmup_frac * total))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warmup, max(0.0, (total - s) / max(1, total - warmup)))
    )

    def embed(batch_texts: list[str]) -> torch.Tensor:
        prep = getattr(model, "preprocess", None) or model.tokenize
        feats = prep(batch_texts)
        feats = {k: (v.to("cpu") if hasattr(v, "to") else v) for k, v in feats.items()}
        return F.normalize(model(feats)["sentence_embedding"], dim=-1)

    log: dict = {"config": asdict(cfg), "n_triples": len(triples), "steps": []}
    model.train()
    t0 = time.perf_counter()
    step = 0
    for epoch in range(cfg.epochs):
        random.Random(cfg.seed + epoch).shuffle(triples)
        for start in range(0, len(triples), cfg.batch_size):
            batch = triples[start : start + cfg.batch_size]
            qs = [train.queries[q] for q, _, _ in batch]
            doc_idx = [p for _, p, _ in batch]
            if cfg.hard_negatives:
                doc_idx += [n for _, _, n in batch if n >= 0]
            q_emb = embed(qs)
            d_emb = embed([texts[i] for i in doc_idx])
            logits = q_emb @ d_emb.T / cfg.temperature
            # Mask in-batch documents that are actually relevant to this query (false negatives).
            mask = torch.zeros_like(logits, dtype=torch.bool)
            for i, (q, _, _) in enumerate(batch):
                for j, di in enumerate(doc_idx):
                    if j != i and train.doc_ids[di] in positives[q]:
                        mask[i, j] = True
            logits = logits.masked_fill(mask, -1e4)
            loss = F.cross_entropy(logits, torch.arange(len(batch)))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            log["steps"].append(
                {
                    "step": step,
                    "epoch": epoch,
                    "loss": float(loss.item()),
                    "lr": float(sched.get_last_lr()[0]),
                    "seconds": time.perf_counter() - t0,
                }
            )
            if step % 10 == 0 or step == total:
                print(f"  step {step}/{total}  loss {loss.item():.4f}", flush=True)
    log["train_seconds"] = time.perf_counter() - t0
    out = Path(out_dir)
    model.save(str(out))
    (out / "train_log.json").write_text(json.dumps(log, indent=1))
    return log

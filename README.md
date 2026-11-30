# Retrieval Lens

[![CI](https://github.com/Vishal-Krishna-Kumar/retrieval-lens/actions/workflows/ci.yml/badge.svg)](https://github.com/Vishal-Krishna-Kumar/retrieval-lens/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)

**Why does retrieval work, and why does it fail?** A leaderboard says *which* retriever scored
higher. This project measures *whether the difference is real* and *which queries it comes from*.
It covers BM25, three open-weight embedding models, hybrid fusion, cross-encoder reranking and a
contrastively fine-tuned bi-encoder, on four BEIR datasets. All of it runs on a CPU.

**[Open the interactive dashboard →](https://vishal-krishna-kumar.github.io/retrieval-lens/)**

![Leaderboard tab of the dashboard: nDCG@10 with 95% bootstrap intervals for ten methods on SciFact](docs/img/overview.png)

Every number below was produced by the [`Experiments`](.github/workflows/experiments.yml) and
[`Experiments (FiQA)`](.github/workflows/experiments-fiqa.yml) workflows. They ran on
GitHub-hosted runners (AMD EPYC 7763, 4 vCPU, 16 GB RAM, no GPU, PyTorch 2.15 CPU) at commit
`abf1c21`, in runs [46310809415](https://github.com/Vishal-Krishna-Kumar/retrieval-lens/actions/runs/46310809415)
and [46310819173](https://github.com/Vishal-Krishna-Kumar/retrieval-lens/actions/runs/46310819173).
Each result file records the run ID and commit it came from.

## What it does

| | |
|---|---|
| **Retrievers** | Okapi BM25 on a sparse matrix (one sparse mat-vec per query); exact dense search with `all-MiniLM-L6-v2`, `BAAI/bge-small-en-v1.5` and `ibm-granite/granite-embedding-small-english-r2`; Reciprocal Rank Fusion of BM25 with each dense model; `ms-marco-MiniLM-L6-v2` cross-encoder reranking the BM25 top-100 |
| **Fine-tuning** | A hand-written InfoNCE training loop for MiniLM, with in-batch negatives, one BM25-mined hard negative per pair and masking of in-batch false negatives. It trains on the **train** split and is evaluated on the disjoint test split |
| **Statistics** | 95% percentile-bootstrap intervals (10,000 resamples), paired randomisation tests (10,000 sign flips) for every pair of methods, Holm–Bonferroni correction, Spearman correlations |
| **Failure analysis** | Per-query lexical overlap with the relevant documents (vocabulary mismatch), outcome buckets (only BM25 / only dense / both / neither), per-query explorer |
| **Geometry** | Anisotropy (mean cosine of random pairs), effective rank (Roy & Vetterli 2007), explained-variance curves, UMAP maps of documents and queries |
| **Cost** | Single-query latency (p50/p95), one-off indexing time and index size |
| **Engineering** | Typed package, 32 pytest tests, ruff + mypy, CI on Python 3.10/3.12/3.13, Docker image with a health check, FastAPI service, GitHub Pages dashboard (Plotly + KaTeX, no build step) |

## Architecture

```mermaid
flowchart LR
    subgraph data[BEIR test collections]
        C[corpus.jsonl]:::d
        Q[queries.jsonl]:::d
        R[qrels/test.tsv]:::d
    end
    subgraph first[First stage]
        B[BM25<br/>sparse matrix]
        D[Dense bi-encoders<br/>MiniLM · BGE · Granite]
        F[Fine-tuned MiniLM<br/>InfoNCE on train split]
    end
    C --> B & D & F
    Q --> B & D & F
    B & D --> H[RRF fusion]
    B --> X[Cross-encoder<br/>rerank top-100]
    B & D & F & H & X --> M[Per-query metrics<br/>nDCG@10 · R@100 · MRR]
    R --> M
    M --> S[Bootstrap CIs<br/>paired tests + Holm]
    M --> A[Failure analysis<br/>vocabulary mismatch]
    D & F --> G[Geometry + UMAP]
    S & A & G --> J[(results/*.json)]
    J --> W[Dashboard<br/>GitHub Pages]
    J --> API[FastAPI service]
    classDef d fill:#eef,stroke:#88a
```

## Results

### nDCG@10 (95% bootstrap CI half-width in brackets)

| Method | SciFact | NFCorpus | ArguAna | FiQA-2018 |
|---|---|---|---|---|
| BM25 | 0.667 (±0.045) | 0.322 (±0.035) | 0.354 (±0.018) | 0.239 (±0.024) |
| MiniLM-L6 | 0.648 (±0.045) | 0.318 (±0.034) | 0.497 (±0.019) | 0.369 (±0.027) |
| BGE-small | 0.703 (±0.044) | 0.342 (±0.035) | **0.597** (±0.018) | **0.391** (±0.028) |
| Granite-R2 small | **0.741** (±0.041) | **0.368** (±0.036) | 0.515 (±0.018) | **0.391** (±0.028) |
| MiniLM-L6 fine-tuned | 0.715 (±0.042) | – | – | 0.320 (±0.026) |
| BM25 + MiniLM (RRF) | 0.696 (±0.043) | 0.351 (±0.035) | 0.471 (±0.019) | 0.370 (±0.027) |
| BM25 + BGE (RRF) | 0.708 (±0.043) | 0.353 (±0.035) | 0.508 (±0.019) | 0.356 (±0.027) |
| BM25 + Granite (RRF) | 0.732 (±0.041) | 0.365 (±0.035) | 0.479 (±0.018) | 0.370 (±0.027) |
| BM25 + MiniLM fine-tuned (RRF) | 0.729 (±0.041) | – | – | 0.386 (±0.027) |
| BM25 → cross-encoder | 0.671 (±0.046) | 0.346 (±0.035) | 0.465 (±0.019) | 0.340 (±0.027) |

Test queries: SciFact 300, NFCorpus 323, ArguAna 1,406, FiQA 648. Corpus sizes: 5,183, 3,633,
8,674 and 57,638 documents. Fine-tuning needs a training split, so it was run on SciFact and FiQA
only. The full table, with Recall@100, is in [`results/RESULTS.md`](results/RESULTS.md).

### Cost (single query, CPU)

| Method | SciFact p50 | FiQA p50 | FiQA one-off indexing |
|---|---|---|---|
| BM25 | 1.4 ms | 20.5 ms | 4.4 s |
| MiniLM-L6 | 18.0 ms | 23.9 ms | 1,499 s |
| BGE-small | 33.4 ms | 40.9 ms | 2,612 s |
| Granite-R2 small | 25.1 ms | 31.2 ms | 1,450 s |
| BM25 → cross-encoder (rerank step only) | 4.0 s | 3.8 s | – |

Dense latency includes encoding the query. Timings come from a shared cloud runner and vary
between runs, so read them as orders of magnitude.

![Quality vs latency on FiQA, with the Pareto frontier](docs/img/tradeoff.png)

### Findings

Every comparison below is a paired randomisation test on the same queries, Holm-corrected over
all method pairs of that dataset.

1. **Dense retrieval does not beat BM25 everywhere.** On SciFact and NFCorpus, MiniLM-L6 is
   statistically tied with BM25 (−0.019 and −0.004, p<sub>Holm</sub> = 1.0). On ArguAna and FiQA,
   all three dense models beat BM25, by +0.13 to +0.24 nDCG@10 (p<sub>Holm</sub> < 0.01).
2. **The gain comes from vocabulary mismatch.** On SciFact, in the fifth of queries whose words
   overlap least with their relevant documents, BM25 scores 0.124 and Granite scores 0.364. In the
   fifth with the most overlap they are level (0.947 vs 0.936). On ArguAna the per-query gain of
   BGE over BM25 correlates with overlap at ρ = −0.377. FiQA is the exception: there dense wins
   in every overlap bin (ρ = −0.031).
3. **Hybrid fusion is not a free win.** RRF lifts the weakest model, MiniLM, by +0.048 on SciFact
   (p<sub>Holm</sub> = 0.019) and +0.033 on NFCorpus (p<sub>Holm</sub> = 0.007). It does nothing
   measurable for BGE or Granite there. Where BM25 is far behind, fusion *hurts*: on ArguAna all
   three hybrids are significantly worse than their dense model alone (BGE −0.089).
4. **Reranking BM25 cannot recover what BM25 never retrieved.** The cross-encoder adds +0.111 on
   ArguAna and +0.101 on FiQA, but only +0.004 on SciFact (p<sub>Holm</sub> = 1.0). It finishes
   below the best single dense model on every dataset (significantly on all but NFCorpus), at
   roughly 100× the latency on CPU.
5. **Fine-tuning helps in-domain, and can hurt.** On SciFact, 12 minutes of CPU training on 919
   query–document pairs lifts MiniLM from 0.648 to 0.715 (p<sub>Holm</sub> = 0.0045). That is
   statistically level with Granite, a model twice its size. On FiQA (one epoch on 4,000 of the
   training pairs), the fine-tuned model alone *dropped* from 0.369 to 0.320 (p<sub>Holm</sub> =
   0.0045), while its hybrid still improved (+0.016, p<sub>Holm</sub> = 0.042). I have not tested
   the cause. One hypothesis is false-negative hard negatives: FiQA questions often have
   several valid answers that are not all judged.
6. **Anisotropy does not predict quality.** Granite is the most anisotropic model (mean random
   cosine 0.727 on SciFact) and also the best on SciFact. Fine-tuning made MiniLM *more* isotropic
   on SciFact (0.132 → 0.073) and slightly less on FiQA (0.082 → 0.105).

![Vocabulary mismatch on ArguAna: nDCG@10 by query–document word overlap](docs/img/mismatch.png)

<details>
<summary>More views: significance matrix, query explorer, embedding map, geometry, fine-tuning</summary>

![Pairwise significance matrix on ArguAna](docs/img/significance.png)
![Per-query explorer: BM25 vs Granite on SciFact](docs/img/explorer.png)
![UMAP embedding map of SciFact](docs/img/map.png)
![Embedding geometry on SciFact](docs/img/geometry.png)
![Fine-tuning loss and before/after nDCG on SciFact](docs/img/finetune.png)

</details>

## Run it

### Dashboard and API in Docker

```bash
docker build -t retrieval-lens .
docker run -p 8000:8000 retrieval-lens
# dashboard: http://localhost:8000   API docs: http://localhost:8000/docs
```

Live BM25 search (`/api/search`) needs a dataset. Mount one with
`-v "$PWD/data:/app/data"` after running `retrieval-lens download scifact`.

### Reproduce the study

```bash
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[models,dev]"

retrieval-lens download scifact            # BEIR data from the Hugging Face Hub (mteb/<name>)
retrieval-lens finetune scifact --epochs 2 # optional: models/minilm-ft-scifact
retrieval-lens run scifact                 # results/scifact.json
retrieval-lens report                      # docs/data/*.json + results/RESULTS.md
retrieval-lens serve                       # http://127.0.0.1:8000
```

SciFact takes about 45 minutes on a 4-core CPU, most of it in encoding and reranking. For FiQA,
`retrieval-lens embed fiqa --models <name>` fills the embedding cache one model at a time; the
FiQA workflow does exactly that in parallel jobs.

### Tests

```bash
pytest -q        # 32 tests, no model downloads (a hashing encoder stands in for neural models)
ruff check . && ruff format --check . && mypy
```

## Project layout

```
retrieval_lens/
  data.py        BEIR loading and download
  text.py        tokeniser shared by BM25 and the overlap analysis
  retrievers.py  BM25 (sparse), exact dense search, top-k, RRF
  encoders.py    sentence-transformers wrappers, embedding cache, cross-encoder
  metrics.py     nDCG@k, Recall@k, MRR@k per query
  stats.py       bootstrap CI, paired randomisation test, Holm, Spearman
  geometry.py    anisotropy, effective rank, explained variance
  analysis.py    lexical overlap, outcome buckets, binned curves
  finetune.py    InfoNCE fine-tuning loop with hard negatives
  experiment.py  runs one dataset end to end and writes the JSON
  report.py      dashboard data + Markdown tables
  api.py, cli.py FastAPI service and command line
docs/            the dashboard (index.html, app.js, style.css, data/, img/)
scripts/         smoke test of the heavy paths, screenshot renderer
```

## Limitations

- **Small models, CPU only.** All encoders have 22–47M parameters, so the conclusions are about
  that regime. Larger embedders and rerankers (for example `bge-reranker-v2`) may change the
  hybrid and reranking findings.
- **Documents are truncated to 256 tokens** for every model, which hurts on the long FiQA and
  ArguAna documents.
- **BM25 uses a simple tokeniser** (stop words plus a light suffix stripper), not Pyserini's
  analyser. It lands close to published BM25 on SciFact (0.667) but is not identical.
- **One training run per fine-tuned model.** The intervals cover the sampling of queries, not
  training-seed variance. FiQA fine-tuning used 4,000 of its training pairs for one epoch, to fit
  the runner's time limit.
- **Exact search only.** There is no ANN index, so latency excludes approximate-search
  trade-offs. At millions of documents, HNSW or IVF-PQ would be needed.
- **Latency is measured on shared cloud CPUs.** An earlier run showed that UMAP's numba threads,
  left running, inflated later timings severalfold. All timing now happens before any UMAP
  projection.
- UMAP maps use every judged document plus a random sample, up to 6,000 per dataset. Distances
  between far-apart clusters are not meaningful.

## Data and licences

SciFact, NFCorpus, ArguAna and FiQA-2018 come from BEIR (Thakur et al., NeurIPS 2021 Datasets
and Benchmarks), loaded from the MTEB mirrors on the Hugging Face Hub. Each dataset keeps its
original licence. The dashboard shows short text snippets for research purposes only. The models
are used under their own licences (Apache 2.0 / MIT). The code in this repository is MIT
licensed.

## References

- Robertson & Zaragoza (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.*
- Cormack, Clarke & Büttcher (2009). *Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods.*
- Thakur et al. (2021). *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models.*
- Smucker, Allan & Carterette (2007). *A comparison of statistical significance tests for information retrieval evaluation.*
- Holm (1979). *A simple sequentially rejective multiple test procedure.*
- van den Oord, Li & Vinyals (2018). *Representation Learning with Contrastive Predictive Coding* (InfoNCE).
- Ethayarajh (2019). *How Contextual are Contextualized Word Representations?* (anisotropy).
- Roy & Vetterli (2007). *The effective rank: a measure of effective dimensionality.*
- McInnes, Healy & Melville (2018). *UMAP.*

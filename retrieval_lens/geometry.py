r"""Embedding-space geometry diagnostics.

* **Anisotropy**: expected cosine similarity of two random documents,
  :math:`\mathbb{E}[\cos(x_i,x_j)]`. An isotropic space gives 0; many sentence encoders give
  clearly positive values (Ethayarajh, 2019), i.e. all vectors live in a narrow cone.
* **Effective rank** (Roy & Vetterli, 2007): with singular values :math:`\sigma_k` of the
  centred embedding matrix and :math:`p_k=\sigma_k/\sum_j\sigma_j`,
  :math:`\mathrm{erank}=\exp(-\sum_k p_k\ln p_k)`. It counts how many directions are really used.
* **Margin**: similarity of a query to its relevant documents minus its similarity to the
  hardest non-relevant document in the top-k. Negative margin = retrieval failure.
"""

from __future__ import annotations

import numpy as np


def anisotropy(emb: np.ndarray, n_pairs: int = 20_000, seed: int = 0) -> float:
    x = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(x), n_pairs)
    j = rng.integers(0, len(x), n_pairs)
    keep = i != j
    return float(np.einsum("ij,ij->i", x[i[keep]], x[j[keep]]).mean())


def singular_values(emb: np.ndarray) -> np.ndarray:
    centred = emb - emb.mean(axis=0, keepdims=True)
    return np.linalg.svd(centred, compute_uv=False)


def effective_rank(emb: np.ndarray) -> float:
    s = singular_values(emb)
    p = s / s.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def explained_variance(emb: np.ndarray) -> np.ndarray:
    """Cumulative fraction of variance captured by the first k principal components."""
    s2 = singular_values(emb) ** 2
    return np.cumsum(s2) / s2.sum()


def cosine_histogram(
    emb: np.ndarray, n_pairs: int = 20_000, bins: int = 60, seed: int = 0
) -> tuple[list[float], list[int]]:
    x = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(x), n_pairs)
    j = rng.integers(0, len(x), n_pairs)
    keep = i != j
    cos = np.einsum("ij,ij->i", x[i[keep]], x[j[keep]])
    counts, edges = np.histogram(cos, bins=bins, range=(-0.2, 1.0))
    centres = (edges[:-1] + edges[1:]) / 2
    return centres.round(4).tolist(), counts.tolist()

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from retrieval_lens.data import Dataset, load_dataset
from retrieval_lens.text import tokenize

FIXTURE = Path(__file__).parent / "fixtures" / "tiny"


@pytest.fixture()
def tiny() -> Dataset:
    return load_dataset(FIXTURE)


class HashEncoder:
    """Deterministic bag-of-words hashing encoder: a stand-in for a neural model in tests."""

    name = "hash"

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def _enc(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                out[i, sum(map(ord, tok)) % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._enc(texts)

    def encode_docs(self, texts: Sequence[str]) -> np.ndarray:
        return self._enc(texts)


@pytest.fixture()
def hash_encoder() -> HashEncoder:
    return HashEncoder()

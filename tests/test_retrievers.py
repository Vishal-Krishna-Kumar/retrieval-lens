import math

import numpy as np
import pytest

from retrieval_lens.retrievers import BM25, DenseRetriever, fuse, rrf, top_k
from retrieval_lens.text import tokenize


def test_tokenize_stopwords_and_stem():
    assert tokenize("The cats are running") == ["cat", "runn"]
    assert tokenize("glass", stem=True) == ["glass"]


def test_top_k_matches_full_sort():
    rng = np.random.default_rng(0)
    s = rng.normal(size=(5, 50))
    idx, sc = top_k(s, 7)
    for row in range(5):
        assert list(idx[row]) == list(np.argsort(-s[row])[:7])
        assert np.all(np.diff(sc[row]) <= 0)


def test_bm25_matches_formula():
    docs = ["apple banana apple", "banana cherry", "cherry cherry cherry date"]
    bm = BM25(k1=1.2, b=0.75).index(["a", "b", "c"], docs)
    lengths = [3, 2, 4]
    avgdl = sum(lengths) / 3

    def expected(tf, dl, df):
        idf = math.log(1 + (3 - df + 0.5) / (df + 0.5))
        return idf * tf * 2.2 / (tf + 1.2 * (1 - 0.75 + 0.75 * dl / avgdl))

    scores = bm.score(["apple cherry"])[0]
    assert scores[0] == pytest.approx(expected(2, 3, 1))
    assert scores[1] == pytest.approx(expected(1, 2, 2))
    assert scores[2] == pytest.approx(expected(3, 4, 2))


def test_bm25_ranks_relevant_first(tiny):
    bm = BM25().index(tiny.doc_ids, tiny.full_texts())
    res = bm.search(["cats that purr"], k=3)
    assert res.ids[0][0] == "d1"
    assert res.seconds >= 0


def test_bm25_unknown_terms_give_zero(tiny):
    bm = BM25().index(tiny.doc_ids, tiny.full_texts())
    assert np.all(bm.score(["zzzz qqqq"]) == 0)


def test_dense_retriever(tiny, hash_encoder):
    dr = DenseRetriever(hash_encoder).index(tiny.doc_ids, tiny.full_texts())
    res = dr.search(["sunlight electricity photovoltaic"], k=2)
    assert res.ids[0][0] == "d4"
    assert len(res.ids[0]) == 2


def test_rrf_basic():
    fused = rrf([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert fused[:2] == ["a", "b"] or fused[:2] == ["b", "a"]
    assert set(fused) == {"a", "b", "c", "d"}
    # b is 2nd and 1st, a is 1st and 2nd: tie broken by id.
    assert fused[0] == "a"


def test_rrf_rewards_agreement():
    fused = rrf([["x", "shared"], ["y", "shared"]], k=1)
    assert fused[0] == "shared"


def test_fuse_shapes(tiny, hash_encoder):
    bm = BM25().index(tiny.doc_ids, tiny.full_texts()).search(["sunlight"], k=5)
    de = (
        DenseRetriever(hash_encoder)
        .index(tiny.doc_ids, tiny.full_texts())
        .search(["sunlight"], k=5)
    )
    f = fuse([bm, de])
    assert len(f.ids) == 1 and len(f.ids[0]) <= 5

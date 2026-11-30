import numpy as np
import pytest

from retrieval_lens import geometry, stats


def test_bootstrap_ci_contains_mean():
    rng = np.random.default_rng(1)
    x = rng.uniform(size=300)
    mean, lo, hi = stats.bootstrap_ci(x, n_boot=2000)
    assert lo < mean < hi
    assert hi - lo < 0.1


def test_randomization_identical_is_not_significant():
    x = np.linspace(0, 1, 100)
    diff, p = stats.paired_randomization_test(x, x, n_perm=2000)
    assert diff == 0 and p == pytest.approx(1.0)


def test_randomization_detects_shift():
    rng = np.random.default_rng(2)
    a = rng.uniform(size=200)
    diff, p = stats.paired_randomization_test(a + 0.1, a, n_perm=2000)
    assert diff == pytest.approx(0.1)
    assert p < 0.01


def test_holm_monotone_and_bounded():
    adj = stats.holm([0.01, 0.04, 0.03, 0.5])
    assert adj[0] == pytest.approx(0.04)
    assert all(0 <= a <= 1 for a in adj)
    order = np.argsort([0.01, 0.04, 0.03, 0.5])
    assert all(np.diff(np.asarray(adj)[order]) >= 0)


def test_spearman():
    assert stats.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert np.isnan(stats.spearman([1], [2]))


def test_anisotropy_isotropic_vs_cone():
    rng = np.random.default_rng(0)
    iso = rng.normal(size=(2000, 64))
    cone = iso + 5.0  # shared offset pushes every vector into one direction
    assert abs(geometry.anisotropy(iso)) < 0.02
    assert geometry.anisotropy(cone) > 0.9


def test_effective_rank_bounds():
    rng = np.random.default_rng(0)
    low = rng.normal(size=(500, 2)) @ rng.normal(size=(2, 32))  # rank 2
    full = rng.normal(size=(500, 32))
    assert geometry.effective_rank(low) < 2.5
    assert geometry.effective_rank(full) > 25
    cum = geometry.explained_variance(full)
    assert cum[-1] == pytest.approx(1.0)


def test_cosine_histogram_counts():
    rng = np.random.default_rng(0)
    centres, counts = geometry.cosine_histogram(rng.normal(size=(200, 16)), n_pairs=1000)
    assert len(centres) == len(counts)
    assert sum(counts) <= 1000

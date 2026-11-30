r"""Statistical testing for paired retrieval comparisons.

Every system is evaluated on the same queries, so differences are *paired*. We use:

* a percentile **bootstrap** confidence interval for the mean of a per-query metric;
* a two-sided **paired randomisation (sign-flip) test** for the mean difference
  :math:`\bar\delta = \frac1n\sum_i (a_i-b_i)`: under :math:`H_0` the sign of each
  :math:`\delta_i` is exchangeable, so :math:`p = \Pr(|\bar\delta^{*}| \ge |\bar\delta|)`
  (Smucker, Allan & Carterette, 2007 recommend this test for IR);
* **Holm-Bonferroni** step-down correction when many pairs are tested at once.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def bootstrap_ci(
    values: Sequence[float], n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """Return (mean, lower, upper) of a percentile bootstrap interval."""
    x = np.asarray(values, dtype=np.float64)
    if x.size == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    means = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)


def paired_randomization_test(
    a: Sequence[float], b: Sequence[float], n_perm: int = 10_000, seed: int = 0
) -> tuple[float, float]:
    """Return (mean difference a-b, two-sided p-value)."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if d.size == 0:
        return float("nan"), float("nan")
    observed = abs(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, d.size))
    null = np.abs((signs * d).mean(axis=1))
    # +1 correction so p is never exactly 0 (Phipson & Smyth, 2010).
    p = (np.sum(null >= observed - 1e-12) + 1) / (n_perm + 1)
    return float(d.mean()), float(p)


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    p = np.asarray(pvalues, dtype=np.float64)
    m = p.size
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted.tolist()


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman rank correlation with average ranks for ties."""
    from scipy.stats import spearmanr

    if len(x) < 3:
        return float("nan")
    rho = spearmanr(np.asarray(x), np.asarray(y)).statistic
    return float(rho)

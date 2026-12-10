"""Statistical procedures shared by the experiments: binomial intervals, exact McNemar tests, Holm correction.

Two numerically different forms of the exact two-sided McNemar p-value are used by the reported tables, and both are
kept so that the stored tables are reproduced exactly:
- mcnemar_exact_p: min(1, 2 * F(min(b, c); b + c, 0.5)), the binomial CDF form;
- mcnemar_binomtest_p: scipy.stats.binomtest(b, b + c, 0.5).pvalue.
For p = 0.5 they are equal mathematically; in floating point they differ by at most a few units in the last place
(2.4e-15 relative, near p = 1), so neither can replace the other without changing stored digits.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import beta, binom, binomtest


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Two-sided Clopper-Pearson interval of k successes in n trials, from the beta quantiles; (nan, nan) if n = 0."""
    if n == 0:
        return (float("nan"), float("nan"))
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))
    return (lo, hi)


def mcnemar_exact_p(b: int, c: int) -> float:
    """Exact two-sided McNemar test on the discordant counts b and c (binomial CDF form)."""
    n = b + c
    return 1.0 if n == 0 else float(min(1.0, 2 * binom.cdf(min(b, c), n, 0.5)))


def mcnemar_binomtest_p(b: int, c: int) -> float:
    """Exact two-sided McNemar test on the discordant counts b and c (scipy binomtest form)."""
    return 1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5, alternative="two-sided").pvalue)


def holm(p) -> np.ndarray:
    """Holm step-down adjusted p-values, in the input order (ties keep their input order)."""
    p = np.asarray(p, dtype=float)
    o = np.argsort(p, kind="stable")
    adj = np.empty(len(p))
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj

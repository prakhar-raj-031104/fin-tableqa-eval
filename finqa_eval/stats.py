"""Statistics: bootstrap CIs, exact McNemar test, chi-square against uniform."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Mean and percentile-bootstrap ``1 - alpha`` CI. Returns ``(mean, lo, hi)``; NaNs if empty."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return (math.nan, math.nan, math.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return (float(arr.mean()), float(lo), float(hi))


def cluster_bootstrap_ci(
    clusters: Sequence[Sequence[float]], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """Bootstrap over clusters (e.g. the 4 rotations of one MCQ item) for the pooled mean."""
    if not clusters:
        return (math.nan, math.nan, math.nan)
    sums = np.array([sum(c) for c in clusters], dtype=float)
    ns = np.array([len(c) for c in clusters], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(clusters), size=(n_boot, len(clusters)))
    means = sums[idx].sum(axis=1) / np.maximum(ns[idx].sum(axis=1), 1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return (float(sums.sum() / ns.sum()), float(lo), float(hi))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts.

    ``b`` = pairs where only condition A is correct, ``c`` = only condition B is correct.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def mcnemar_from_pairs(a: Sequence[bool], b: Sequence[bool]) -> dict[str, float | int]:
    """McNemar test for two paired boolean outcome vectors."""
    if len(a) != len(b):
        raise ValueError("paired vectors must have equal length")
    only_a = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    only_b = sum(1 for x, y in zip(a, b, strict=True) if y and not x)
    return {"n": len(a), "only_a": only_a, "only_b": only_b, "p_value": mcnemar_exact(only_a, only_b)}


def chi_square_uniform(counts: Sequence[int]) -> dict[str, float]:
    """Chi-square goodness-of-fit of ``counts`` against a uniform distribution."""
    from scipy.stats import chi2

    total = sum(counts)
    k = len(counts)
    if total == 0 or k < 2:
        return {"chi2": math.nan, "dof": float(k - 1), "p_value": math.nan}
    exp = total / k
    stat = sum((c - exp) ** 2 / exp for c in counts)
    return {"chi2": float(stat), "dof": float(k - 1), "p_value": float(chi2.sf(stat, k - 1))}

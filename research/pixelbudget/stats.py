"""Paired statistics and mask diagnostics (pure functions, no I/O)."""
from __future__ import annotations

import itertools
import math

import numpy as np


def paired_comparison(a: list[float], b: list[float], n_resamples: int, seed: int) -> dict:
    """a, b: per-seed accuracies, same seed order. Returns wins/ties/losses of a over b and a
    percentile-bootstrap 95% CI of the mean paired difference (resampling seeds with replacement)."""
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_resamples, len(d)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"n_seeds": len(d), "mean_diff": float(d.mean()), "ci95_low": float(lo), "ci95_high": float(hi),
            "a_wins": int((d > 0).sum()), "ties": int((d == 0).sum()), "a_losses": int((d < 0).sum())}


def pairwise_jaccard(masks: list[np.ndarray]) -> dict:
    """Mean/min/max Jaccard overlap over all pairs of boolean masks."""
    vals = []
    for a, b in itertools.combinations(masks, 2):
        union = np.logical_or(a, b).sum()
        vals.append(np.logical_and(a, b).sum() / union if union else 1.0)
    if not vals:
        return {"pairs": 0, "mean": None, "min": None, "max": None}
    return {"pairs": len(vals), "mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals))}


def expected_random_jaccard(k: int, n: int) -> float:
    """Exact expected Jaccard of two independent uniform random k-subsets of n items.
    Intersection I is hypergeometric; Jaccard = I / (2k - I). Computed by summing over I."""
    total = 0.0
    for i in range(0, k + 1):
        if k - i > n - k:
            continue
        p = math.comb(k, i) * math.comb(n - k, k - i) / math.comb(n, k)
        total += p * (i / (2 * k - i))
    return total


def constant_fraction(mask: np.ndarray, always_zero: np.ndarray) -> float:
    """Fraction of kept pixels that are exactly zero in every training image."""
    kept = mask.astype(bool)
    return float(always_zero[kept].mean()) if kept.any() else 0.0

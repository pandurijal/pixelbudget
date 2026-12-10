import numpy as np
import pytest

from pixelbudget.stats import constant_fraction, expected_random_jaccard, pairwise_jaccard, paired_comparison


def test_paired_comparison_counts_and_determinism() -> None:
    a = [0.9, 0.8, 0.7, 0.6]
    b = [0.8, 0.8, 0.9, 0.5]
    r1 = paired_comparison(a, b, 2000, seed=1)
    r2 = paired_comparison(a, b, 2000, seed=1)
    assert r1 == r2
    assert (r1["a_wins"], r1["ties"], r1["a_losses"]) == (2, 1, 1)
    assert r1["ci95_low"] <= r1["mean_diff"] <= r1["ci95_high"]


def test_bootstrap_ci_excludes_zero_for_consistent_gap() -> None:
    r = paired_comparison([0.9] * 10, [0.5] * 10, 1000, 0)
    assert r["ci95_low"] > 0 and r["a_wins"] == 10


def test_pairwise_jaccard() -> None:
    a = np.array([1, 1, 0, 0], bool)
    b = np.array([0, 1, 1, 0], bool)
    r = pairwise_jaccard([a, b, a])
    assert r["pairs"] == 3 and r["max"] == 1.0 and r["min"] == pytest.approx(1 / 3)


def test_expected_random_jaccard_matches_simulation() -> None:
    rng = np.random.default_rng(0)
    n, k = 40, 8
    sims = []
    for _ in range(4000):
        a = np.zeros(n, bool); a[rng.choice(n, k, replace=False)] = True
        b = np.zeros(n, bool); b[rng.choice(n, k, replace=False)] = True
        sims.append((a & b).sum() / (a | b).sum())
    assert expected_random_jaccard(k, n) == pytest.approx(np.mean(sims), abs=0.01)
    assert expected_random_jaccard(n, n) == pytest.approx(1.0)


def test_constant_fraction() -> None:
    always_zero = np.array([1, 1, 0, 0], bool)
    assert constant_fraction(np.array([1, 0, 1, 0], bool), always_zero) == 0.5

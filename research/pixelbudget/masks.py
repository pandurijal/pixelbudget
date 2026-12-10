"""Mask generators. A mask is a float tensor of shape (H*W,) with values 0 or 1."""
from __future__ import annotations

import math

import torch

IMG_H = 28
IMG_W = 28


def budget_to_k(percent: float, n_pixels: int = IMG_H * IMG_W) -> int:
    """Number of pixels kept for a budget in percent (rounded, at least 1)."""
    return max(1, min(n_pixels, round(percent / 100.0 * n_pixels)))


def _indices_to_mask(idx: torch.Tensor, n_pixels: int) -> torch.Tensor:
    mask = torch.zeros(n_pixels)
    mask[idx] = 1.0
    return mask


def random_mask(k: int, n_pixels: int, seed: int) -> torch.Tensor:
    """Exactly k pixels chosen uniformly at random, reproducible from the seed."""
    g = torch.Generator().manual_seed(seed)
    return _indices_to_mask(torch.randperm(n_pixels, generator=g)[:k], n_pixels)


def uniform_grid_shape(k: int, h: int, w: int) -> tuple[int, int]:
    """Smallest near-square grid (rows, cols) with rows * cols >= k that fits in h x w."""
    rows = max(1, min(h, round(math.sqrt(k))))
    cols = math.ceil(k / rows)
    while cols > w:  # only possible if rows was clamped; add rows instead
        rows += 1
        cols = math.ceil(k / rows)
    return rows, cols


def uniform_mask(k: int, h: int = IMG_H, w: int = IMG_W) -> torch.Tensor:
    """Regular grid of about k pixels, as evenly spread as possible.

    Handling of budgets that do not divide evenly: take the near-square grid with
    rows * cols >= k, place its points at cell centres, then drop the surplus
    points by an evenly spaced subsample of the grid points (row-major order).
    The result keeps exactly k pixels. When rows * cols == k the pattern is a
    perfectly regular grid.
    """
    n = h * w
    if not 1 <= k <= n:
        raise ValueError(f"k must be in [1, {n}], got {k}")
    rows, cols = uniform_grid_shape(k, h, w)
    ys = [int((i + 0.5) * h / rows) for i in range(rows)]
    xs = [int((j + 0.5) * w / cols) for j in range(cols)]
    points = [y * w + x for y in ys for x in xs]  # row-major, all distinct
    total = len(points)
    if total > k:
        keep = [round(i * (total - 1) / (k - 1)) for i in range(k)] if k > 1 else [total // 2]
        points = [points[i] for i in keep]
    return _indices_to_mask(torch.tensor(points), n)


def topk_mask(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Hard mask keeping the k highest-scoring pixels (ties broken by lowest index)."""
    n = scores.numel()
    if not 1 <= k <= n:
        raise ValueError(f"k must be in [1, {n}], got {k}")
    order = torch.argsort(scores.detach().flatten(), descending=True, stable=True)
    return _indices_to_mask(order[:k], n)


def variance_scores(x: torch.Tensor) -> torch.Tensor:
    """Per-pixel variance across the (training) images. x: (N, n_pixels)."""
    return x.var(dim=0, unbiased=True)


def anova_f_scores(x: torch.Tensor, y: torch.Tensor, n_classes: int = 10) -> torch.Tensor:
    """Per-pixel one-way ANOVA F-statistic of the pixel value against the class label.

    F = [sum_c n_c (mean_c - mean)^2 / (C - 1)] / [sum_c sum_i (x_i - mean_c)^2 / (N - C)].
    A pixel with zero within-class variance gets score 0 (this includes constant pixels),
    so no NaN or inf can enter the ranking.
    """
    n = x.shape[0]
    onehot = torch.nn.functional.one_hot(y, n_classes).float()  # (N, C)
    counts = onehot.sum(0)  # (C,)
    present = counts > 0
    c_eff = int(present.sum().item())
    class_means = (onehot.T @ x) / counts.clamp(min=1).unsqueeze(1)  # (C, P)
    grand = x.mean(0)
    ssb = (counts.unsqueeze(1) * (class_means - grand) ** 2).sum(0)
    ssw = ((x - onehot @ class_means) ** 2).sum(0)
    f = (ssb / max(c_eff - 1, 1)) / (ssw / max(n - c_eff, 1))
    return torch.where(ssw > 0, f, torch.zeros_like(f))

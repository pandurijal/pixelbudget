"""L1-regularised multinomial logistic regression (written from scratch) used only to rank pixels.

Trained on the training images and labels only. A regularisation path (lambda from large to small, warm
started) is followed with accelerated proximal gradient (FISTA); for each budget k we stop at the first
lambda with at least k pixels that have a non-zero weight in some class and keep the top-k pixels by
score = sum over classes of |weight|. If the path ends before reaching k non-zero pixels, the top-k pixels
by score at the end of the path are used. Pixels are not standardised (values stay in [0, 1]).
"""
from __future__ import annotations

import torch

from .masks import topk_mask


def _soft_threshold(w: torch.Tensor, t: float) -> torch.Tensor:
    return torch.sign(w) * torch.clamp(w.abs() - t, min=0.0)


def _lipschitz(x: torch.Tensor, iters: int = 30) -> float:
    """Upper bound for the gradient Lipschitz constant of the mean softmax cross-entropy: 0.5 * (s_max^2 + 1)."""
    g = torch.Generator().manual_seed(0)
    v = torch.randn(x.shape[1], generator=g)
    v /= v.norm()
    for _ in range(iters):
        u = x.T @ (x @ v) / x.shape[0]
        v = u / u.norm()
    s2 = (v @ (x.T @ (x @ v) / x.shape[0])).item()
    return 0.5 * (s2 + 1.0)


def l1_masks(
    x: torch.Tensor, y: torch.Tensor, ks: list[int], n_classes: int = 10,
    ratio: float = 0.85, iters: int = 150, lam_min_ratio: float = 1e-4,
) -> dict[int, torch.Tensor]:
    """Return {k: hard mask with exactly k pixels} for every k in ks. Deterministic."""
    n, p = x.shape
    onehot = torch.nn.functional.one_hot(y, n_classes).float()
    prior = onehot.mean(0)
    lip = _lipschitz(x)
    g0 = x.T @ (prior - onehot) / n  # gradient at W = 0 with the optimal bias
    lam_max = g0.abs().max().item()
    w = torch.zeros(p, n_classes)
    b = torch.log(prior.clamp(min=1e-8))
    pending = sorted(set(ks))
    out: dict[int, torch.Tensor] = {}
    lam = lam_max
    score = w.abs().sum(1)
    while pending and lam > lam_max * lam_min_ratio:
        lam *= ratio
        zw, zb, t = w.clone(), b.clone(), 1.0
        for _ in range(iters):
            probs = torch.softmax(x @ zw + zb, dim=1) - onehot
            gw, gb = x.T @ probs / n, probs.mean(0)
            w_new = _soft_threshold(zw - gw / lip, lam / lip)
            b_new = zb - gb / lip
            t_new = (1 + (1 + 4 * t * t) ** 0.5) / 2
            zw = w_new + (t - 1) / t_new * (w_new - w)
            zb = b_new + (t - 1) / t_new * (b_new - b)
            w, b, t = w_new, b_new, t_new
        score = w.abs().sum(1)
        n_nonzero = int((score > 0).sum().item())
        while pending and n_nonzero >= pending[0]:
            k = pending.pop(0)
            out[k] = topk_mask(score, k)
    for k in pending:  # path ended: fall back to the top-k absolute weights at the last lambda
        out[k] = topk_mask(score, k)
    return out

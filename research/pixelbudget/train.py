"""Training: the final classifier (fixed hard mask) and Stage A of the learned strategy (soft mask)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .config import Config
from .models import MLP


def _batches(n: int, batch_size: int, gen: torch.Generator):
    perm = torch.randperm(n, generator=gen)
    for i in range(0, n, batch_size):
        yield perm[i : i + batch_size]


# Separate noise streams, so that sigma = 0 leaves initialisation and batch order exactly as before.
NOISE_SEED_STAGE_A = 30_000
NOISE_SEED_STAGE_B = 40_000


def add_noise(x: torch.Tensor, sigma: float, gen: torch.Generator) -> torch.Tensor:
    """Additive Gaussian noise, no clipping. The caller multiplies by the mask, so only kept pixels carry noise."""
    if sigma == 0:
        return x
    return x + sigma * torch.randn(x.shape, generator=gen)


def train_classifier(
    x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, cfg: Config, seed: int, sigma: float = 0.0
) -> MLP:
    """Train a fresh MLP on mask-multiplied inputs. Same epochs/lr/batch size for every strategy.
    With sigma > 0, fresh noise is drawn for every minibatch."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = MLP(x.shape[1], cfg.hidden)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    noise_gen = torch.Generator().manual_seed(NOISE_SEED_STAGE_B + seed)
    for _ in range(cfg.epochs):
        for idx in _batches(x.shape[0], cfg.batch_size, gen):
            opt.zero_grad()
            F.cross_entropy(model(add_noise(x[idx], sigma, noise_gen) * mask), y[idx]).backward()
            opt.step()
    return model


def temperature(step: int, total_steps: int, t_start: float, t_end: float) -> float:
    """Geometric annealing from t_start to t_end."""
    if total_steps <= 1:
        return t_end
    return t_start * (t_end / t_start) ** (step / (total_steps - 1))


def fit_learned_scores(
    x: torch.Tensor, y: torch.Tensor, k: int, cfg: Config, seed: int, sigma: float = 0.0
) -> torch.Tensor:
    """Stage A: train classifier + per-pixel scores with a soft mask sigmoid(score / T).

    Loss = cross-entropy + penalty * ((sum(mask) - k) / k)^2, with T lowered during training.
    Returns the learned scores; the hard mask and the Stage B classifier are made by the caller.
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    n_pix = x.shape[1]
    model = MLP(n_pix, cfg.hidden)
    scores = torch.nn.Parameter(0.01 * torch.randn(n_pix))
    opt = torch.optim.Adam(
        [
            {"params": model.parameters(), "lr": cfg.lr},
            {"params": [scores], "lr": cfg.score_lr},
        ]
    )
    steps_per_epoch = -(-x.shape[0] // cfg.batch_size)
    total = cfg.learned_epochs * steps_per_epoch
    step = 0
    noise_gen = torch.Generator().manual_seed(NOISE_SEED_STAGE_A + seed)
    for _ in range(cfg.learned_epochs):
        for idx in _batches(x.shape[0], cfg.batch_size, gen):
            t = temperature(step, total, cfg.temp_start, cfg.temp_end)
            soft = torch.sigmoid(scores / t)
            loss = F.cross_entropy(model(add_noise(x[idx], sigma, noise_gen) * soft), y[idx])
            loss = loss + cfg.penalty * ((soft.sum() - k) / k) ** 2
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
    return scores.detach()

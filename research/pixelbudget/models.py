"""Classifier: a small MLP. A masked pixel is set to 0 by multiplying the input with the mask."""
from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, n_in: int = 784, hidden: int = 64, n_out: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, n_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MaskedMLP(nn.Module):
    """MLP with a fixed hard mask applied to the input (used for evaluation and ONNX export)."""

    def __init__(self, mlp: MLP, mask: torch.Tensor) -> None:
        super().__init__()
        self.mlp = mlp
        self.register_buffer("mask", mask.clone().float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x * self.mask)

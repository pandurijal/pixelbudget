"""MNIST loading and the train/validation split. The test set is loaded separately, only for the final evaluation."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import torch

N_TRAIN_FULL = 60_000


@dataclass
class Split:
    x_train: torch.Tensor  # (N, 784) float in [0, 1]
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    train_idx: torch.Tensor  # indices into the 60,000 official training images
    val_idx: torch.Tensor


def split_indices(n: int, val_size: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed-seed random split of range(n) into (train_idx, val_idx), disjoint by construction."""
    if not 0 < val_size < n:
        raise ValueError("val_size must be in (0, n)")
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    return perm[val_size:].sort().values, perm[:val_size].sort().values


def make_split(x: torch.Tensor, y: torch.Tensor, val_size: int, seed: int) -> Split:
    train_idx, val_idx = split_indices(x.shape[0], val_size, seed)
    return Split(x[train_idx], y[train_idx], x[val_idx], y[val_idx], train_idx, val_idx)


def _load_raw(root: str, train: bool, download: bool) -> tuple[torch.Tensor, torch.Tensor]:
    from torchvision.datasets import MNIST  # imported here so tests never need torchvision data

    ds = MNIST(root=root, train=train, download=download)
    x = ds.data.reshape(ds.data.shape[0], -1).float() / 255.0
    return x, ds.targets.long()


def load_train_val(root: str, val_size: int, seed: int, download: bool = False) -> Split:
    """Official 60,000 training images split into train and validation. Does not touch the test set."""
    x, y = _load_raw(root, train=True, download=download)
    return make_split(x, y, val_size, seed)


def load_test(root: str, download: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """The 10,000 official test images. Call only for the final evaluation."""
    return _load_raw(root, train=False, download=download)


def image_hashes(x: torch.Tensor) -> set[str]:
    return {hashlib.sha1(row.numpy().tobytes()).hexdigest() for row in x}


def count_content_overlap(x_selection: torch.Tensor, x_test: torch.Tensor) -> int:
    """Number of test images whose pixels are byte-identical to a train/val image (content-level leakage check)."""
    return len(image_hashes(x_selection) & image_hashes(x_test))


def shuffle_train_labels(split: Split, seed: int) -> Split:
    """Copy of the split with the TRAINING labels randomly permuted. Validation labels stay real."""
    perm = torch.randperm(split.y_train.shape[0], generator=torch.Generator().manual_seed(seed))
    return Split(split.x_train, split.y_train[perm], split.x_val, split.y_val, split.train_idx, split.val_idx)


def shuffle_val_labels(split: Split, seed: int) -> Split:
    """Copy of the split with the VALIDATION labels randomly permuted (independent of the training permutation)."""
    perm = torch.randperm(split.y_val.shape[0], generator=torch.Generator().manual_seed(seed))
    return Split(split.x_train, split.y_train, split.x_val, split.y_val[perm], split.train_idx, split.val_idx)

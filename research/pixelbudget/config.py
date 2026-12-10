"""Configuration: every setting lives in config.yaml and is loaded here."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Config:
    seeds: int
    budgets_percent: list[float]
    data_root: str
    val_size: int
    split_seed: int
    hidden: int
    epochs: int
    batch_size: int
    lr: float
    learned_epochs: int
    score_lr: float
    penalty: float
    temp_start: float
    temp_end: float
    tune_budgets_percent: list[float]
    tune_penalties: list[float]
    tune_temp_ends: list[float]
    tune_seeds: int
    sanity_tol: float
    shuffle_seeds: int
    shuffle_train_seed_offset: int
    shuffle_val_seed_offset: int
    tune_train_lrs: list[float]
    tune_train_epochs: list[int]
    shuffle_budgets_percent: list[float]
    sens_budgets_percent: list[float]
    sens_penalties: list[float]
    sens_temp_ends: list[float]
    sens_epochs: list[int]
    sens_seeds: int
    bootstrap_resamples: int
    bootstrap_seed: int
    n_examples: int
    examples_seed: int
    result_dir: str
    noise_sigmas: list[float]
    noise_seeds: int

    def with_updates(self, **kwargs: object) -> "Config":
        return replace(self, **kwargs)


def load_config(path: str | Path = "config.yaml") -> Config:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return Config(**raw)

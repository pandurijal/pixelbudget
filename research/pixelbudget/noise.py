"""Gaussian noise experiment. Noise is added to pixel values and then multiplied by the mask.

Scenarios (column `scenario`):
  clean_train   masks from results/masks.npz, classifier trained clean, tested at every sigma
  noise_train   mask chosen and classifier trained at sigma, tested at the same sigma
  clean_mask    clean learned mask, classifier trained at sigma, tested at the same sigma

At sigma = 0 all three coincide, so only clean_train has sigma-0 rows. At 100 percent there is no
mask to choose, so it is stored once under the strategy name `all_pixels`.
No hyperparameter is retuned for noise. Each seed is written to its own file and skipped if present.

    python -m pixelbudget.noise [--seeds N] [--out results/noise]
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from .config import Config, load_config
from .data import Split, load_test, load_train_val
from .evaluate import accuracy
from .l1 import l1_masks
from .masks import anova_f_scores, budget_to_k, topk_mask, variance_scores
from .plots import STRATEGIES
from .train import add_noise, fit_learned_scores, train_classifier

# independent noise streams (training streams are in train.py)
EVAL_TEST_SEED = 50_000
EVAL_VAL_SEED = 60_000
SELECT_SEED = 70_000
FIELDS = ["scenario", "strategy", "budget_percent", "k", "seed", "train_sigma", "test_sigma", "val_acc", "test_acc"]


def noisy(x: torch.Tensor, sigma: float, seed: int) -> torch.Tensor:
    """One fixed noise draw. The same (seed, sigma) gives the same noise to every strategy and budget."""
    return add_noise(x, sigma, torch.Generator().manual_seed(seed))


def noisy_masks(split: Split, ks: list[int], sigma: float, seed: int, cfg: Config,
                clean: dict[str, torch.Tensor]) -> dict[tuple[str, int], torch.Tensor]:
    """Masks chosen from noisy training images. random and uniform use no data, so they keep the clean mask."""
    x = noisy(split.x_train, sigma, SELECT_SEED + seed)
    var, f = variance_scores(x), anova_f_scores(x, split.y_train)
    l1 = l1_masks(x, split.y_train, ks)
    out = {}
    for k, b in zip(ks, [b for b in cfg.budgets_percent if b < 100]):
        out[("random", k)] = clean[f"random|{b:g}|{seed}"]
        out[("uniform", k)] = clean[f"uniform|{b:g}|{seed}"]
        out[("variance", k)] = topk_mask(var, k)
        out[("anova", k)] = topk_mask(f, k)
        out[("l1", k)] = l1[k]
        out[("learned", k)] = topk_mask(fit_learned_scores(split.x_train, split.y_train, k, cfg, seed, sigma), k)
    return out


def run_seed(cfg: Config, split: Split, test: tuple, clean: dict[str, torch.Tensor], seed: int) -> tuple[list, dict]:
    x_test, y_test = test
    sigmas = cfg.noise_sigmas
    test_x = {s: noisy(x_test, s, EVAL_TEST_SEED + seed) for s in sigmas}
    val_x = {s: noisy(split.x_val, s, EVAL_VAL_SEED + seed) for s in sigmas}
    budgets = [b for b in cfg.budgets_percent if b < 100]
    ks = [budget_to_k(b) for b in budgets]
    records, new_masks = [], {}

    def run(scenario, strategy, b, mask, train_sigma, test_sigmas):
        model = train_classifier(split.x_train, split.y_train, mask, cfg, seed, train_sigma)
        for s in test_sigmas:
            records.append({"scenario": scenario, "strategy": strategy, "budget_percent": b, "k": int(mask.sum()),
                            "seed": seed, "train_sigma": train_sigma, "test_sigma": s,
                            "val_acc": accuracy(model, val_x[s], split.y_val, mask),
                            "test_acc": accuracy(model, test_x[s], y_test, mask)})

    t0 = time.time()
    for b in budgets:
        for strategy in STRATEGIES:
            run("clean_train", strategy, b, clean[f"{strategy}|{b:g}|{seed}"], 0.0, sigmas)
    run("clean_train", "all_pixels", 100, torch.ones(784), 0.0, sigmas)
    print(f"seed {seed} clean_train {time.time() - t0:.0f}s", flush=True)

    for sigma in [s for s in sigmas if s > 0]:
        t0 = time.time()
        masks = noisy_masks(split, ks, sigma, seed, cfg, clean)
        print(f"seed {seed} sigma {sigma:g} masks {time.time() - t0:.0f}s", flush=True)
        for b, k in zip(budgets, ks):
            for strategy in STRATEGIES:
                run("noise_train", strategy, b, masks[(strategy, k)], sigma, [sigma])
                new_masks[f"{strategy}|{b:g}|{seed}|{sigma:g}"] = masks[(strategy, k)].numpy().astype(bool)
            run("clean_mask", "learned", b, clean[f"learned|{b:g}|{seed}"], sigma, [sigma])
        run("noise_train", "all_pixels", 100, torch.ones(784), sigma, [sigma])
        print(f"seed {seed} sigma {sigma:g} done {time.time() - t0:.0f}s", flush=True)
    return records, new_masks


def main() -> None:
    ap = argparse.ArgumentParser(prog="pixelbudget.noise")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--out", default="results/noise")
    a = ap.parse_args()
    cfg = load_config(a.config)
    tuning = json.loads((Path(cfg.result_dir) / "tuning.json").read_text())["best"]
    cfg = cfg.with_updates(penalty=tuning["penalty"], temp_end=tuning["temp_end"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    split = load_train_val(cfg.data_root, cfg.val_size, cfg.split_seed)
    test = load_test(cfg.data_root)
    z = np.load(Path(cfg.result_dir) / "masks.npz")
    clean = {key: torch.from_numpy(z[key].astype(np.float32)) for key in z.files}
    for seed in range(a.seeds if a.seeds is not None else cfg.noise_seeds):
        path = out / f"seed_{seed}.csv"
        if path.exists():
            continue
        t0 = time.time()
        records, masks = run_seed(cfg, split, test, clean, seed)
        np.savez_compressed(out / f"masks_seed_{seed}.npz", **masks)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(records)
        tmp.rename(path)
        print(f"SEED {seed} TOTAL {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

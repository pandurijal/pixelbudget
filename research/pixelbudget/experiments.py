"""Label-shuffle control and sensitivity study. Both report validation AND test accuracy for every cell;
nothing here feeds back into the main configuration."""
from __future__ import annotations

import itertools
import time

import torch

from .config import Config
from .data import Split, shuffle_train_labels
from .evaluate import accuracy
from .masks import budget_to_k
from .run import make_mask
from .train import train_classifier


def _learned_run(cfg: Config, split: Split, b: float, seed: int, test: tuple) -> dict:
    k = budget_to_k(b)
    mask = make_mask("learned", k, seed, split, cfg)
    model = train_classifier(split.x_train, split.y_train, mask, cfg, seed)
    return {"val_acc": accuracy(model, split.x_val, split.y_val, mask), "test_acc": accuracy(model, *test, mask)}


def shuffle_control(cfg: Config, split: Split, test: tuple) -> dict:
    """Learned pipeline (Stage A and B) trained on shuffled training labels; real validation and test labels."""
    records = []
    for b in cfg.shuffle_budgets_percent:
        for seed in range(cfg.shuffle_seeds):
            shuffled = shuffle_train_labels(split, seed=1000 + seed)
            r = _learned_run(cfg, shuffled, b, seed, test)
            records.append({"budget_percent": b, "seed": seed, **r})
            print(f"shuffle {b:g}% seed {seed}: val={r['val_acc']:.4f} test={r['test_acc']:.4f}", flush=True)
    counts = torch.bincount(test[1], minlength=10).float() / test[1].numel()
    return {"records": records, "chance_uniform": 0.1, "majority_class_share_test": counts.max().item(),
            "penalty": cfg.penalty, "temp_end": cfg.temp_end, "epochs": cfg.epochs}


def sensitivity(cfg: Config, split: Split, test: tuple) -> dict:
    """Learned strategy over penalty x final temperature x training length; random and uniform at each length for reference."""
    records = []
    for b, epochs in itertools.product(cfg.sens_budgets_percent, cfg.sens_epochs):
        for penalty, temp_end in itertools.product(cfg.sens_penalties, cfg.sens_temp_ends):
            c = cfg.with_updates(penalty=penalty, temp_end=temp_end, epochs=epochs, learned_epochs=epochs)
            for seed in range(cfg.sens_seeds):
                t0 = time.time()
                r = _learned_run(c, split, b, seed, test)
                records.append({"strategy": "learned", "budget_percent": b, "epochs": epochs, "penalty": penalty,
                                "temp_end": temp_end, "seed": seed, **r})
                print(f"sens {b:g}% ep={epochs} pen={penalty:g} T={temp_end:g} seed {seed}: val={r['val_acc']:.4f} test={r['test_acc']:.4f} ({time.time() - t0:.1f}s)", flush=True)
        c = cfg.with_updates(epochs=epochs, learned_epochs=epochs)
        for strategy in ("random", "uniform"):
            for seed in range(cfg.sens_seeds):
                k = budget_to_k(b)
                mask = make_mask(strategy, k, seed, split, c)
                model = train_classifier(split.x_train, split.y_train, mask, c, seed)
                records.append({"strategy": strategy, "budget_percent": b, "epochs": epochs, "penalty": None,
                                "temp_end": None, "seed": seed,
                                "val_acc": accuracy(model, split.x_val, split.y_val, mask),
                                "test_acc": accuracy(model, *test, mask)})
    return {"records": records}


def shuffle_control_v2(cfg: Config, split: Split, test: tuple, shuffle_val: bool,
                       strategies: tuple[str, ...] = ("learned", "random", "anova")) -> dict:
    """Label-shuffle control with per-run diagnostics. Training labels are permuted (seed = offset + seed);
    with shuffle_val the validation labels are permuted independently. Test labels stay real. Nothing in the
    pipeline reads validation labels, there is no checkpoint selection, and epochs and hyperparameters are fixed.
    The ANOVA ranking is computed from the shuffled training labels."""
    from .data import shuffle_val_labels
    from .evaluate import predict

    x_test, y_test = test
    n_test = y_test.numel()
    test_share = (torch.bincount(y_test, minlength=10).float() / n_test)
    records = []
    majority_train_class = None
    for seed in range(cfg.shuffle_seeds):
        sh = shuffle_train_labels(split, seed=cfg.shuffle_train_seed_offset + seed)
        if shuffle_val:
            sh = shuffle_val_labels(sh, seed=cfg.shuffle_val_seed_offset + seed)
        majority_train_class = int(torch.bincount(sh.y_train, minlength=10).argmax())
        for b in cfg.shuffle_budgets_percent:
            k = budget_to_k(b)
            for strategy in strategies:
                mask = make_mask(strategy, k, seed, sh, cfg)
                model = train_classifier(sh.x_train, sh.y_train, mask, cfg, seed)
                pred, _ = predict(model, x_test, mask)
                records.append({
                    "strategy": strategy, "budget_percent": b, "seed": seed,
                    "val_acc": accuracy(model, sh.x_val, sh.y_val, mask),
                    "test_acc": (pred == y_test).float().mean().item(),
                    "pred_fraction": (torch.bincount(pred, minlength=10).float() / n_test).tolist(),
                    "per_class_acc": [((pred[y_test == c] == c).float().mean().item()) for c in range(10)]})
        print(f"shuffle2 seed {seed} done (shuffle_val={shuffle_val})", flush=True)
    return {"shuffle_val": shuffle_val, "records": records, "test_class_share": test_share.tolist(),
            "majority_train_class": majority_train_class,
            "majority_class_test_acc": test_share[majority_train_class].item(),
            "epochs": cfg.epochs, "penalty": cfg.penalty, "temp_end": cfg.temp_end,
            "val_labels_used_for_anything_but_reporting": False}

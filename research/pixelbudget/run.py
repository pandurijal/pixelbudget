"""Command line entry point.

    python -m pixelbudget.run tune  [--out DIR]                 # choose learned hyperparameters on validation only
    python -m pixelbudget.run grid  [--seeds N] [--budgets ..]  # validation accuracy only
    python -m pixelbudget.run grid --final [--export-onnx]      # also evaluates the test set, once
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch

from .config import Config, load_config
from .data import Split, count_content_overlap, load_test, load_train_val
from .evaluate import accuracy, aggregate, predict, sanity_checks
from .export import export_onnx
from .l1 import l1_masks
from .masks import anova_f_scores, budget_to_k, random_mask, topk_mask, uniform_mask, variance_scores
from .plots import STRATEGIES, plot_accuracy_vs_budget, plot_learned_masks, plot_masked_examples, plot_selection_grid
from .train import fit_learned_scores, train_classifier

N_PIX = 784


def make_mask(strategy: str, k: int, seed: int, split: Split, cfg: Config) -> torch.Tensor:
    if strategy == "random":
        return random_mask(k, N_PIX, seed=seed * 10_007 + k)
    if strategy == "uniform":
        return uniform_mask(k)
    if strategy == "variance":  # training set only
        return topk_mask(variance_scores(split.x_train), k)
    if strategy == "anova":  # training set and training labels only
        return topk_mask(anova_f_scores(split.x_train, split.y_train), k)
    if strategy == "l1":  # training set and training labels only; path computed once per split
        if k == N_PIX:
            return torch.ones(N_PIX)
        cache = getattr(split, "_l1_cache", None)
        if cache is None:
            cache = split._l1_cache = l1_masks(split.x_train, split.y_train, sorted({budget_to_k(b) for b in cfg.budgets_percent if b < 100} | {k}))
        if k not in cache:
            cache.update(l1_masks(split.x_train, split.y_train, [k]))
        return cache[k]
    if strategy == "learned":
        if k == N_PIX:  # nothing to choose
            return torch.ones(N_PIX)
        scores = fit_learned_scores(split.x_train, split.y_train, k, cfg, seed)  # Stage A
        return topk_mask(scores, k)
    raise ValueError(strategy)


def run_grid(
    cfg: Config, split: Split, seeds: list[int], budgets: list[float],
    test: tuple[torch.Tensor, torch.Tensor] | None = None, log: bool = True,
    cfgs: dict[str, Config] | None = None,
) -> dict:
    """Train every strategy at every budget and seed. Stage B (fresh classifier, fixed hard mask) is what is evaluated."""
    assert set(split.train_idx.tolist()).isdisjoint(split.val_idx.tolist()), "train/val leakage"
    records: list[dict] = []
    masks: dict[tuple[str, float, int], torch.Tensor] = {}
    seed0_models: dict[tuple[str, float], tuple] = {}
    baselines: dict[int, dict[str, float | None]] = {}
    timing: dict[str, float] = {s: 0.0 for s in [*STRATEGIES, "baseline"]}
    ones = torch.ones(N_PIX)
    for seed in seeds:
        t0 = time.time()
        base = train_classifier(split.x_train, split.y_train, ones, cfg, seed)
        timing["baseline"] += time.time() - t0
        baselines[seed] = {
            "val_acc": accuracy(base, split.x_val, split.y_val, ones),
            "test_acc": accuracy(base, *test, ones) if test else None,
        }
        for b in budgets:
            k = budget_to_k(b)
            for strategy in STRATEGIES:
                t0 = time.time()
                c = cfgs[strategy] if cfgs else cfg  # per-strategy training settings only when requested
                mask = make_mask(strategy, k, seed, split, c)
                model = train_classifier(split.x_train, split.y_train, mask, c, seed)
                timing[strategy] += time.time() - t0
                masks[(strategy, b, seed)] = mask
                rec = {"strategy": strategy, "budget_percent": b, "k": k, "seed": seed,
                       "val_acc": accuracy(model, split.x_val, split.y_val, mask),
                       "test_acc": accuracy(model, *test, mask) if test else None}
                records.append(rec)
                if seed == seeds[0]:
                    seed0_models[(strategy, b)] = (model, mask)
                if log:
                    print(f"seed {seed} {b:>5g}% {strategy:<8} k={k:<4} val={rec['val_acc']:.4f}  ({time.time() - t0:.1f}s)", flush=True)
    return {"records": records, "masks": masks, "models": seed0_models, "baselines": baselines, "timing": timing}


def tune(cfg: Config, split: Split) -> dict:
    """Pick (penalty, temp_end) for the learned strategy by mean validation accuracy. Baselines are not tuned."""
    results = []
    for penalty, temp_end in itertools.product(cfg.tune_penalties, cfg.tune_temp_ends):
        c = cfg.with_updates(penalty=penalty, temp_end=temp_end)
        accs = []
        for b in cfg.tune_budgets_percent:
            k = budget_to_k(b)
            for seed in range(cfg.tune_seeds):
                mask = make_mask("learned", k, seed, split, c)
                model = train_classifier(split.x_train, split.y_train, mask, c, seed)
                accs.append(accuracy(model, split.x_val, split.y_val, mask))
        mean = sum(accs) / len(accs)
        results.append({"penalty": penalty, "temp_end": temp_end, "mean_val_acc": mean})
        print(f"penalty={penalty:<6g} temp_end={temp_end:<6g} mean val acc={mean:.4f}", flush=True)
    best = max(results, key=lambda r: r["mean_val_acc"])
    return {"grid": results, "best": best, "tuned_on_budgets_percent": cfg.tune_budgets_percent,
            "seeds": cfg.tune_seeds, "selection_set": "validation"}


def tune_training(cfg: Config, split: Split) -> dict:
    """Per strategy, pick (lr, epochs) by mean validation accuracy at the tuning budgets. Validation only."""
    out: dict[str, dict] = {}
    for strategy in STRATEGIES:
        grid = []
        for lr, epochs in itertools.product(cfg.tune_train_lrs, cfg.tune_train_epochs):
            c = cfg.with_updates(lr=lr, epochs=epochs, learned_epochs=epochs)
            accs = []
            for b in cfg.tune_budgets_percent:
                k = budget_to_k(b)
                for seed in range(cfg.tune_seeds):
                    mask = make_mask(strategy, k, seed, split, c)
                    model = train_classifier(split.x_train, split.y_train, mask, c, seed)
                    accs.append(accuracy(model, split.x_val, split.y_val, mask))
            grid.append({"lr": lr, "epochs": epochs, "mean_val_acc": sum(accs) / len(accs)})
            print(f"{strategy:<8} lr={lr:<7g} epochs={epochs:<3} val={grid[-1]['mean_val_acc']:.4f}", flush=True)
        best = max(grid, key=lambda g: g["mean_val_acc"])  # first maximum wins ties
        out[strategy] = {"grid": grid, "best": {"lr": best["lr"], "epochs": best["epochs"]}}
    return {"strategies": out, "tuned_on_budgets_percent": cfg.tune_budgets_percent, "seeds": cfg.tune_seeds,
            "selection_set": "validation"}


def write_outputs(out: Path, cfg: Config, res: dict, split: Split, test: tuple | None,
                  overlap: int | None, final: bool, tuning: dict | None, do_onnx: bool) -> None:
    out.mkdir(parents=True, exist_ok=True)
    metric = "test_acc" if final else "val_acc"
    records = res["records"]
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["strategy", "budget_percent", "k", "seed", "val_acc", "test_acc"])
        w.writeheader(); w.writerows(records)
    base = {s: v[metric] for s, v in res["baselines"].items()}
    sanity = sanity_checks(records, res["masks"], base, cfg.sanity_tol, overlap, metric)
    agg = [{"strategy": s, "budget_percent": b, **{k2: v for k2, v in d.items()}}
           for (s, b), d in sorted(aggregate(records, metric).items())]
    with open(out / "results.json", "w") as f:
        json.dump({"metric": metric, "final_test_evaluation": final, "config": cfg.__dict__, "tuning": tuning,
                   "unmasked_baseline": res["baselines"], "records": records, "aggregate": agg,
                   "sanity_checks": sanity, "seconds": res["timing"]}, f, indent=2)
    np.savez_compressed(out / "masks.npz", **{f"{s}|{b:g}|{sd}": m.numpy().astype(bool) for (s, b, sd), m in res["masks"].items()})
    np_masks = {key: m.numpy() for key, m in res["masks"].items()}
    plot_accuracy_vs_budget(records, metric, sum(base.values()) / len(base), out / "accuracy_vs_budget.png")
    plot_learned_masks(np_masks, out / "learned_masks.png")
    plot_selection_grid(np_masks, out / "selection_frequency.png")
    shown = [b for b in (5, 10) if any(bb == b for (_, bb, _) in np_masks)]
    if shown:
        plot_masked_examples(split.x_val[:10].numpy(), np_masks, shown, out / "masked_examples.png")
    if final and test is not None:
        write_examples(out, cfg, res, test)
    if do_onnx:
        total = export_onnx(res["models"], out / "onnx")
        print(f"ONNX export: {len(res['models'])} files, total {total / 1024:.1f} KiB")
    print("sanity checks:", json.dumps(sanity, indent=2))


def write_examples(out: Path, cfg: Config, res: dict, test: tuple[torch.Tensor, torch.Tensor]) -> None:
    """20 fixed test digits. The masked image is image * mask (masks are stored once per strategy and budget)."""
    x_test, y_test = test
    idx = torch.randperm(x_test.shape[0], generator=torch.Generator().manual_seed(cfg.examples_seed))[: cfg.n_examples]
    x = x_test[idx]
    entries, mask_store = [], {}
    for (strategy, b), (model, mask) in sorted(res["models"].items()):
        pred, conf = predict(model, x, mask)
        mask_store[f"{strategy}|{b:g}"] = torch.nonzero(mask).flatten().tolist()
        entries.append({"strategy": strategy, "budget_percent": b, "k": int(mask.sum()),
                        "predictions": pred.tolist(), "confidences": [round(c, 4) for c in conf.tolist()]})
    with open(out / "examples.json", "w") as f:
        json.dump({"note": "Models and masks are from the first seed. masked image = image * mask (kept pixel indices in kept_pixels).",
                   "test_indices": idx.tolist(), "labels": y_test[idx].tolist(),
                   "images_0_255": [[round(v * 255) for v in row] for row in x.tolist()],
                   "kept_pixels": mask_store, "results": entries}, f)


def main() -> None:
    ap = argparse.ArgumentParser(prog="pixelbudget")
    ap.add_argument("command", choices=["tune", "tune-training", "grid", "shuffle", "shuffle2", "sensitivity", "analyze", "analyze-shuffle"])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default=None, help="output folder (default: result_dir from the config)")
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--budgets", type=float, nargs="+", default=None)
    ap.add_argument("--final", action="store_true", help="also evaluate the test set (do this once, at the end)")
    ap.add_argument("--export-onnx", action="store_true")
    ap.add_argument("--compare-v1", default=None, help="analyze: folder with the v1 results.csv")
    ap.add_argument("--repro", default=None, help="analyze: folder of the repeat run to compare against")
    ap.add_argument("--shuffle-val", action="store_true", help="shuffle2: also shuffle the validation labels")
    ap.add_argument("--tuning-file", default=None, help="penalty/temperature choice (default: <out>/tuning.json)")
    ap.add_argument("--training-tuning", default=None, help="grid: per-strategy lr/epochs file; enables per-strategy settings")
    ap.add_argument("--download", action="store_true", help="allow downloading MNIST (off by default)")
    a = ap.parse_args()

    cfg = load_config(a.config)
    out = Path(a.out or cfg.result_dir)
    split = load_train_val(cfg.data_root, cfg.val_size, cfg.split_seed, download=a.download)

    tuning = None
    tuning_path = Path(a.tuning_file) if a.tuning_file else out / "tuning.json"
    if a.command != "tune" and tuning_path.exists():
        tuning = json.loads(tuning_path.read_text())
        cfg = cfg.with_updates(penalty=tuning["best"]["penalty"], temp_end=tuning["best"]["temp_end"])
        print("using tuned hyperparameters:", tuning["best"])

    if a.command == "tune-training":
        out.mkdir(parents=True, exist_ok=True)
        result = tune_training(cfg, split)
        (out / "training_tuning.json").write_text(json.dumps(result, indent=2))
        print({s: v["best"] for s, v in result["strategies"].items()})
        return

    if a.command == "shuffle2":
        from .experiments import shuffle_control_v2

        out.mkdir(parents=True, exist_ok=True)
        test = load_test(cfg.data_root, download=False)
        result = shuffle_control_v2(cfg, split, test, shuffle_val=a.shuffle_val)
        (out / ("shuffle_control_shuffledval.json" if a.shuffle_val else "shuffle_control_realval.json")).write_text(json.dumps(result))
        return

    if a.command in ("shuffle", "sensitivity"):
        from .experiments import sensitivity, shuffle_control

        out.mkdir(parents=True, exist_ok=True)
        test = load_test(cfg.data_root, download=False)
        if a.command == "shuffle":
            result = shuffle_control(cfg, split, test)
            name = "shuffle_control.json"
        else:
            result = sensitivity(cfg, split, test)
            name = "sensitivity.json"
        (out / name).write_text(json.dumps(result, indent=2))
        return

    if a.command == "analyze-shuffle":
        from .analysis import analyze_shuffle

        analyze_shuffle(out, Path(a.compare_v1) if a.compare_v1 else None)
        return

    if a.command == "analyze":
        from .analysis import analyze

        analyze(cfg, split, out, Path(a.compare_v1) if a.compare_v1 else None, Path(a.repro) if a.repro else None)
        return

    if a.command == "tune":
        out.mkdir(parents=True, exist_ok=True)
        result = tune(cfg, split)
        (out / "tuning.json").write_text(json.dumps(result, indent=2))
        print("best:", result["best"])
        return

    seeds = list(range(a.seeds if a.seeds is not None else cfg.seeds))
    budgets = a.budgets if a.budgets is not None else cfg.budgets_percent
    test = load_test(cfg.data_root, download=a.download) if a.final else None
    overlap = count_content_overlap(torch.cat([split.x_train, split.x_val]), test[0]) if test else None
    t0 = time.time()
    cfgs = None
    if a.training_tuning:  # per-strategy lr/epochs; budget 100 is skipped (no shared unmasked reference then)
        tt = json.loads(Path(a.training_tuning).read_text())["strategies"]
        cfgs = {s: cfg.with_updates(lr=v["best"]["lr"], epochs=v["best"]["epochs"], learned_epochs=v["best"]["epochs"]) for s, v in tt.items()}
        budgets = [b for b in budgets if b < 100]
        print("per-strategy settings:", {s: v["best"] for s, v in tt.items()})
    res = run_grid(cfg, split, seeds, budgets, test, cfgs=cfgs)
    print(f"total {time.time() - t0:.1f}s; per-strategy seconds: { {k: round(v, 1) for k, v in res['timing'].items()} }")
    write_outputs(out, cfg, res, split, test, overlap, a.final, tuning, a.export_onnx)


if __name__ == "__main__":
    main()

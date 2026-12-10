"""Collect the numbers the web page needs from the results files.

Nothing is recomputed except per-pixel keep frequencies (from masks.npz) and the
min/max of the sensitivity grid. Everything else is copied from the files in
results/. Usage (from research/):  python -m pixelbudget.web_data --out ../web/src/data
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def _load(path: Path):
    with open(path) as f:
        return json.load(f)


def _selection_frequency(masks_path: Path, budgets: list[int]) -> dict:
    z = np.load(masks_path)
    out: dict[str, dict] = {}
    for strategy in ("random", "uniform", "variance", "anova", "l1", "learned"):
        for b in budgets:
            keys = [k for k in z.keys() if k.startswith(f"{strategy}|{b}|")]
            if not keys:
                continue
            freq = np.mean([z[k].astype(float) for k in keys], axis=0)
            out[f"{strategy}|{b}"] = {"n_masks": len(keys), "freq": [round(float(v), 4) for v in freq]}
    return out


def _sensitivity(path: Path) -> list[dict]:
    cells: dict[tuple, list[float]] = {}
    for r in _load(path)["records"]:
        if r["penalty"] is None:
            continue
        key = (r["budget_percent"], r["epochs"], r["penalty"], r["temp_end"])
        cells.setdefault(key, []).append(r["test_acc"])
    rows = []
    for b in sorted({k[0] for k in cells}):
        means = [float(np.mean(v)) for k, v in cells.items() if k[0] == b]
        rows.append({"budget_percent": b, "n_cells": len(means), "min_test_acc": min(means), "max_test_acc": max(means)})
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="../web/src/data")
    a = p.parse_args()
    res, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    main_res = _load(res / "results.json")
    ana = _load(res / "analysis.json")
    ps_ana = _load(res / "per_strategy" / "analysis.json")
    tt = _load(res / "training_tuning.json")
    sh = _load(res / "shuffle_analysis.json")
    cfg = main_res["config"]

    summary_keys = ("strategy", "budget_percent", "mean", "std", "median", "n", "mask_is_deterministic")
    shuffle_keys = ("strategy", "budget_percent", "n", "mean", "median", "std", "min", "max",
                    "runs_above_majority_by_1pt", "mean_max_predicted_class_fraction")
    data = {
        "seeds": ana["seeds"],
        "val_size": cfg["val_size"],
        "shared_settings": {"hidden": cfg["hidden"], "epochs": cfg["epochs"], "lr": cfg["lr"]},
        "learned_settings": {"penalty": main_res["tuning"]["best"]["penalty"],
                             "temp_end": main_res["tuning"]["best"]["temp_end"]},
        "unmasked_baseline_mean_test_acc": main_res["sanity_checks"]["unmasked_baseline_mean"],
        "deterministic_mask_strategies": ana["deterministic_mask_strategies"],
        "shared": [{k: r[k] for k in summary_keys if k in r} for r in ana["summary"]],
        "per_strategy": [{k: r[k] for k in summary_keys if k in r} for r in ps_ana["summary"]],
        "per_strategy_settings": {s: v["best"] for s, v in tt["strategies"].items()},
        "per_strategy_tuning": {"budgets_percent": tt["tuned_on_budgets_percent"], "seeds": tt["seeds"],
                                "selection_set": tt["selection_set"]},
        "learned_vs_random": [{k: r[k] for k in ("budget_percent", "mean_diff", "ci95_low", "ci95_high", "a_wins", "n_seeds")}
                              for r in ana["learned_vs_random"]],
        "sensitivity_learned": _sensitivity(res / "v1b" / "sensitivity.json"),
    }
    shuffle = {
        "majority_class": sh["majority_train_class"],
        "majority_class_test_acc": sh["majority_class_test_acc"],
        "summary": [{k: r[k] for k in shuffle_keys if k in r} for r in sh["summary"]
                    if r["labels"] == "real validation labels"],
        "real_vs_shuffled_validation_identical": sh["real_vs_shuffled_validation"]["identical"],
    }
    ex = _load(res / "examples.json")
    budgets = sorted({r["budget_percent"] for r in ex["results"]})
    for name, obj in (("results", data), ("shuffle", shuffle), ("examples", ex),
                      ("selection_frequency", _selection_frequency(res / "masks.npz", budgets))):
        with open(out / f"{name}.json", "w") as f:
            json.dump(obj, f, separators=(",", ":"))
    noise = _load(res / "noise" / "summary.json")
    keys = ("scenario", "sigma", "budget_percent", "learned_minus", "mean_diff", "ci95_low", "ci95_high")
    with open(out / "noise.json", "w") as f:
        json.dump({"seeds": noise["n_seeds"],
                   "vs_best_baseline": [{k: r[k] for k in keys} for r in noise["comparisons"]
                                        if r["learned_minus"].startswith("best_baseline:")]}, f, separators=(",", ":"))
    print("wrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()

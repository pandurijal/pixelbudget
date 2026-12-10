"""Tables, paired statistics, mask diagnostics and figures for the noise experiment (reads saved results only).

    python -m pixelbudget.noise_report [--dir results/noise]
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import load_config
from .evaluate import aggregate
from .plots import STRATEGIES
from .stats import pairwise_jaccard, paired_comparison

STYLE = {"random": ("#f47230", "o"), "uniform": ("#00b894", "s"), "variance": ("#f2a600", "^"),
         "anova": ("#008a17", "v"), "l1": ("#ee7fac", "D"), "learned": ("#6a4ce2", "*")}
CLEAN_MASK_LABEL = "learned, clean mask + noisy training"


def load_records(d: Path) -> list[dict]:
    records = []
    for p in sorted(d.glob("seed_*.csv")):
        with open(p) as f:
            for r in csv.DictReader(f):
                for k in ("budget_percent", "train_sigma", "test_sigma", "val_acc", "test_acc"):
                    r[k] = float(r[k])
                r["seed"] = int(r["seed"])
                records.append(r)
    return records


def check_against_clean_run(records: list[dict], path: Path) -> dict:
    """At sigma = 0 the test accuracies must equal the original noise-free run."""
    with open(path) as f:
        old = {(r["strategy"], float(r["budget_percent"]), int(r["seed"])): float(r["test_acc"]) for r in csv.DictReader(f)}
    diffs = [abs(r["test_acc"] - old[("learned" if r["strategy"] == "all_pixels" else r["strategy"],
                                      r["budget_percent"], r["seed"])])
             for r in records if r["scenario"] == "clean_train" and r["test_sigma"] == 0]
    return {"cells_compared": len(diffs), "max_abs_diff": max(diffs)}


class Table:
    """Per-seed test accuracy by (scenario, strategy, budget, sigma). sigma 0 is shared by all scenarios."""

    def __init__(self, records: list[dict]) -> None:
        self.cells: dict[tuple, dict[int, float]] = defaultdict(dict)
        for r in records:
            self.cells[(r["scenario"], r["strategy"], r["budget_percent"], r["test_sigma"])][r["seed"]] = r["test_acc"]

    def values(self, scenario: str, strategy: str, budget: float, sigma: float) -> list[float]:
        if sigma == 0:
            scenario = "clean_train"
        cell = self.cells[(scenario, strategy, budget, sigma)]
        return [cell[s] for s in sorted(cell)]

    def stat(self, *key) -> tuple[float, float]:
        v = np.asarray(self.values(*key)) * 100
        return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def markdown_tables(t: Table, budgets: list[float], sigmas: list[float]) -> str:
    out = []
    for scenario, title in (("clean_train", "(a) trained clean, tested with noise"),
                            ("noise_train", "(b) mask and classifier trained at the test sigma")):
        for sigma in sigmas:
            if scenario == "noise_train" and sigma == 0:
                continue
            cols = STRATEGIES + (["clean mask"] if scenario == "noise_train" else [])
            out += [f"\n### {title}, sigma = {sigma:g}\n",
                    "| Budget | " + " | ".join(cols) + " |", "|" + " --- |" * (len(cols) + 1)]
            for b in budgets:
                cells = []
                for c in cols:
                    m, s = t.stat("clean_mask", "learned", b, sigma) if c == "clean mask" else t.stat(scenario, c, b, sigma)
                    cells.append(f"{m:.1f} ± {s:.1f}")
                out.append(f"| {b:g}% | " + " | ".join(cells) + " |")
            m, s = t.stat(scenario, "all_pixels", 100, sigma)
            out.append(f"\nAll 784 pixels, same setting: {m:.1f} ± {s:.1f}")
    return "\n".join(out) + "\n"


def comparisons(t: Table, budgets: list[float], sigmas: list[float], n_boot: int, seed: int) -> list[dict]:
    """Paired by seed, in accuracy points. The `best baseline` is picked by its mean test accuracy in that cell."""
    out = []
    for scenario, sigma, b in itertools.product(("clean_train", "noise_train"), sigmas, budgets):
        if scenario == "noise_train" and sigma == 0:
            continue
        best = max((s for s in STRATEGIES if s != "learned"), key=lambda s: t.stat(scenario, s, b, sigma)[0])
        others = [("best_baseline:" + best, t.values(scenario, best, b, sigma))]
        if scenario == "noise_train":
            others += [("clean_mask_noisy_classifier", t.values("clean_mask", "learned", b, sigma)),
                       ("clean_training", t.values("clean_train", "learned", b, sigma))]
        for name, vals in others:
            r = paired_comparison(t.values(scenario, "learned", b, sigma), vals, n_boot, seed)
            out.append({"scenario": scenario, "sigma": sigma, "budget_percent": b, "learned_minus": name,
                        **{k: (v * 100 if k in ("mean_diff", "ci95_low", "ci95_high") else v) for k, v in r.items()}})
    return out


def learned_masks(d: Path, clean_path: Path, budgets: list[float], sigmas: list[float], n: int) -> dict:
    """{(budget, sigma): [boolean mask per seed]}"""
    clean = np.load(clean_path)
    out = {(b, 0.0): [clean[f"learned|{b:g}|{s}"] for s in range(n)] for b in budgets}
    noisy = {s: np.load(d / f"masks_seed_{s}.npz") for s in range(n)}
    for b, sigma in itertools.product(budgets, [s for s in sigmas if s > 0]):
        out[(b, sigma)] = [noisy[s][f"learned|{b:g}|{s}|{sigma:g}"] for s in range(n)]
    return out


def neighbour_fraction(m: np.ndarray) -> float:
    """Share of kept pixels that have at least one kept pixel directly above, below, left or right."""
    g = np.pad(m.reshape(28, 28).astype(bool), 1)
    nb = g[:-2, 1:-1] | g[2:, 1:-1] | g[1:-1, :-2] | g[1:-1, 2:]
    return float(nb[g[1:-1, 1:-1]].mean())


def mask_diagnostics(masks: dict, budgets: list[float], sigmas: list[float]) -> list[dict]:
    """Jaccard between noisy and clean masks of DIFFERENT seeds, next to clean-vs-clean across seeds."""
    out = []
    for b, sigma in itertools.product(budgets, sigmas):
        a, c = masks[(b, sigma)], masks[(b, 0.0)]
        cross = [(x & y).sum() / (x | y).sum() for i, x in enumerate(a) for j, y in enumerate(c) if i != j]
        out.append({"budget_percent": b, "sigma": sigma,
                    "jaccard_with_clean_other_seed": float(np.mean(cross)),
                    "jaccard_within_this_sigma": pairwise_jaccard(a)["mean"],
                    "neighbour_fraction": float(np.mean([neighbour_fraction(m) for m in a]))})
    return out


def _lines(ax, t: Table, scenario: str, xs: list, key) -> None:
    for s in STRATEGIES:
        color, marker = STYLE[s]
        st = [t.stat(scenario, s, *key(x)) for x in xs]
        ax.errorbar(xs, [v[0] for v in st], yerr=[v[1] for v in st], label=s, color=color, marker=marker,
                    lw=1.8, ms=7 if s == "learned" else 5, capsize=2)
    if scenario == "noise_train":
        st = [t.stat("clean_mask", "learned", *key(x)) for x in xs]
        ax.errorbar(xs, [v[0] for v in st], yerr=[v[1] for v in st], label=CLEAN_MASK_LABEL,
                    color=STYLE["learned"][0], ls="--", marker="x", lw=1.5, capsize=2)


def _finish(fig, axes, path: Path, title: str) -> None:
    for ax in axes.ravel():
        ax.grid(alpha=0.25)
        ax.set_ylim(0, 100)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles, labels = axes[-1, -1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=9, frameon=False)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(path, dpi=140)
    plt.close(fig)


ROWS = (("clean_train", "(a) trained clean"), ("noise_train", "(b) trained with noise"))


def plot_budget(t: Table, budgets: list[float], sigmas: list[float], path: Path, n: int) -> None:
    fig, axes = plt.subplots(2, len(sigmas), figsize=(3.3 * len(sigmas), 6.6), sharey=True, squeeze=False)
    for r, (scenario, name) in enumerate(ROWS):
        for c, sigma in enumerate(sigmas):
            ax = axes[r, c]
            _lines(ax, t, scenario, budgets, lambda b, s=sigma: (b, s))
            ax.set_xscale("log")
            ax.set_xticks(budgets, [f"{b:g}%" for b in budgets])
            ax.minorticks_off()
            ax.set_title(f"{name}, test sigma {sigma:g}", fontsize=9)
            if r == 1:
                ax.set_xlabel("pixels kept")
        axes[r, 0].set_ylabel("test accuracy (%)")
    _finish(fig, axes, path, f"MNIST: accuracy vs pixel budget (mean ± std, {n} seeds)")


def plot_sigma(t: Table, budgets: list[float], sigmas: list[float], path: Path, n: int) -> None:
    fig, axes = plt.subplots(2, len(budgets), figsize=(2.9 * len(budgets), 6.6), sharey=True, squeeze=False)
    for r, (scenario, name) in enumerate(ROWS):
        for c, b in enumerate(budgets):
            ax = axes[r, c]
            _lines(ax, t, scenario, sigmas, lambda s, b=b: (b, s))
            ax.set_xticks(sigmas, [f"{s:g}" for s in sigmas])
            ax.set_title(f"{name}, {b:g}% pixels", fontsize=9)
            if r == 1:
                ax.set_xlabel("noise sigma")
        axes[r, 0].set_ylabel("test accuracy (%)")
    _finish(fig, axes, path, f"MNIST: accuracy vs noise (mean ± std, {n} seeds)")


def plot_masks(masks: dict, budgets: list[float], sigmas: list[float], path: Path, n: int) -> None:
    fig, axes = plt.subplots(len(sigmas), len(budgets), figsize=(2.0 * len(budgets), 2.0 * len(sigmas)), squeeze=False)
    for r, sigma in enumerate(sigmas):
        for c, b in enumerate(budgets):
            ax = axes[r, c]
            im = ax.imshow(np.stack(masks[(b, sigma)]).mean(0).reshape(28, 28), cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f"{b:g}%", fontsize=10)
        axes[r, 0].set_ylabel("clean" if sigma == 0 else f"sigma {sigma:g}", fontsize=10)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, label=f"fraction of {n} seeds that kept the pixel")
    fig.suptitle("Learned masks: trained clean vs trained with noise", fontsize=11)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(prog="pixelbudget.noise_report")
    ap.add_argument("--dir", default="results/noise")
    a = ap.parse_args()
    cfg = load_config("config.yaml")
    d, res = Path(a.dir), Path(cfg.result_dir)
    records = load_records(d)
    seeds = sorted({r["seed"] for r in records})
    n = len(seeds)
    assert seeds == list(range(n))
    budgets = [float(b) for b in cfg.budgets_percent if b < 100]
    sigmas = [float(s) for s in cfg.noise_sigmas]
    t = Table(records)
    masks = learned_masks(d, res / "masks.npz", budgets, sigmas, n)
    summary = {
        "n_seeds": n, "sigmas": sigmas,
        "sigma0_check": check_against_clean_run(records, res / "results.csv"),
        "aggregate": [{"scenario": k[0], "strategy": k[1], "budget_percent": k[2], "test_sigma": k[3],
                       **aggregate([{"strategy": k[1], "budget_percent": k[2], "test_acc": v} for v in cell.values()],
                                   "test_acc")[(k[1], k[2])]} for k, cell in sorted(t.cells.items())],
        "comparisons": comparisons(t, budgets, sigmas, cfg.bootstrap_resamples, cfg.bootstrap_seed),
        "mask_diagnostics": mask_diagnostics(masks, budgets, sigmas),
    }
    (d / "summary.json").write_text(json.dumps(summary, indent=2))
    (d / "tables.md").write_text(markdown_tables(t, budgets, sigmas))
    plot_budget(t, budgets, sigmas, d / "accuracy_vs_budget.png", n)
    plot_sigma(t, budgets, sigmas, d / "accuracy_vs_sigma.png", n)
    plot_masks(masks, budgets, sigmas, d / "masks_clean_vs_noise.png", n)
    print("sigma-0 check:", summary["sigma0_check"], "seeds:", n)


if __name__ == "__main__":
    main()

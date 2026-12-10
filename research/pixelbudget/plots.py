"""Figures. All plots read only saved results, never recompute anything."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .evaluate import aggregate

STRATEGIES = ["random", "uniform", "variance", "anova", "l1", "learned"]
DETERMINISTIC_MASK = {"uniform", "variance", "anova", "l1"}  # mask does not depend on the seed
COLORS = {"random": "#d95f02", "uniform": "#1b9e77", "variance": "#e6ab02", "anova": "#66a61e", "l1": "#e7298a", "learned": "#7570b3"}


def plot_accuracy_vs_budget(records: list[dict], metric: str, baseline: float | None, path: Path) -> None:
    agg = aggregate(records, metric)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for s in STRATEGIES:
        pts = sorted((b, v) for (st, b), v in agg.items() if st == s)
        if not pts:
            continue
        b = [p[0] for p in pts]
        ax.errorbar(b, [p[1]["mean"] * 100 for p in pts], yerr=[p[1]["std"] * 100 for p in pts],
                    label=s, color=COLORS[s], marker="o", capsize=3)
    if baseline is not None:
        ax.axhline(baseline * 100, color="gray", ls="--", lw=1, label="all pixels (unmasked)")
    ax.set_xscale("log")
    budgets = sorted({b for _, b in agg})
    ax.set_xticks(budgets, [f"{b:g}%" for b in budgets])
    ax.minorticks_off()
    ax.set_xlabel("pixels kept (budget)")
    ax.set_ylabel(f"{'test' if metric == 'test_acc' else 'validation'} accuracy (%)")
    ax.set_title("MNIST, MLP: accuracy vs pixel budget (mean ± std over seeds)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_learned_masks(masks: dict[tuple[str, float, int], np.ndarray], path: Path) -> None:
    budgets = sorted({b for (s, b, _) in masks if s == "learned" and b < 100})
    fig, axes = plt.subplots(1, len(budgets), figsize=(2.4 * len(budgets), 2.9), squeeze=False)
    for ax, b in zip(axes[0], budgets):
        stack = np.stack([m for (s, bb, _), m in masks.items() if s == "learned" and bb == b])
        im = ax.imshow(stack.mean(0).reshape(28, 28), cmap="viridis", vmin=0, vmax=1)
        ax.set_title(f"{b:g}% (n={len(stack)} seeds)", fontsize=9)
        ax.axis("off")
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="fraction of seeds that kept the pixel")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_masked_examples(
    images: np.ndarray, masks: dict[tuple[str, float, int], np.ndarray], budgets: list[float], path: Path
) -> None:
    """Rows: original, then each strategy (seed 0), for each budget. Columns: example digits."""
    n = images.shape[0]
    rows = [("original", None, None)] + [(s, b, s) for b in budgets for s in STRATEGIES]
    fig, axes = plt.subplots(len(rows), n, figsize=(1.0 * n, 1.05 * len(rows)), squeeze=False)
    for r, (label, b, s) in enumerate(rows):
        for c in range(n):
            img = images[c].reshape(28, 28)
            if s is not None:
                img = img * masks[(s, b, 0)].reshape(28, 28)
            axes[r, c].imshow(img, cmap="gray", vmin=0, vmax=1)
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
        axes[r, 0].set_ylabel(label if b is None else f"{s}\n{b:g}%", fontsize=7, rotation=0, ha="right", va="center")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_selection_grid(masks: dict[tuple[str, float, int], np.ndarray], path: Path) -> None:
    """Selection frequency heatmaps: one row per strategy, one column per budget below 100%."""
    budgets = sorted({b for (_, b, _) in masks if b < 100})
    strategies = [s for s in STRATEGIES if any(k[0] == s for k in masks)]
    fig, axes = plt.subplots(len(strategies), len(budgets), figsize=(1.9 * len(budgets), 1.95 * len(strategies)), squeeze=False)
    im = None
    for r, s in enumerate(strategies):
        for c, b in enumerate(budgets):
            stack = np.stack([m for (st, bb, _), m in masks.items() if st == s and bb == b])
            im = axes[r, c].imshow(stack.mean(0).reshape(28, 28), cmap="viridis", vmin=0, vmax=1)
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(f"{b:g}%", fontsize=9)
        axes[r, 0].set_ylabel(s, fontsize=9)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label="fraction of seeds that kept the pixel")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_shuffle_hist(groups: dict[tuple[str, float], dict[str, list[float]]], majority: float, path: Path) -> None:
    """groups[(strategy, budget)] = {label: test accuracies}. One panel per strategy and budget."""
    strategies = sorted({s for s, _ in groups}, key=STRATEGIES.index)
    budgets = sorted({b for _, b in groups})
    fig, axes = plt.subplots(len(budgets), len(strategies), figsize=(3.6 * len(strategies), 2.6 * len(budgets)), squeeze=False, sharex=True)
    bins = np.linspace(0.06, 0.20, 29)
    for r, b in enumerate(budgets):
        for c, s in enumerate(strategies):
            ax = axes[r, c]
            for (label, vals), color in zip(groups[(s, b)].items(), ["#4c72b0", "#dd8452"]):
                ax.hist(np.asarray(vals), bins=bins, alpha=0.6, color=color, label=label)
            ax.axvline(0.10, color="gray", ls=":", lw=1)
            ax.axvline(majority, color="red", ls="--", lw=1)
            ax.set_title(f"{s}, {b:g}%", fontsize=9)
            if r == len(budgets) - 1:
                ax.set_xlabel("test accuracy")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Label-shuffle control (dotted: 10%, dashed: majority-class predictor)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

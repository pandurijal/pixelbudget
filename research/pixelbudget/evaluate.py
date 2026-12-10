"""Evaluation helpers: accuracy, predictions, aggregation across seeds, sanity checks."""
from __future__ import annotations

import math
from collections import defaultdict

import torch

from .models import MLP


@torch.no_grad()
def predict(model: MLP, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (predicted class, confidence = softmax probability of that class)."""
    probs = torch.softmax(model(x * mask), dim=1)
    conf, pred = probs.max(dim=1)
    return pred, conf


@torch.no_grad()
def accuracy(model: MLP, x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> float:
    pred, _ = predict(model, x, mask)
    return (pred == y).float().mean().item()


def aggregate(records: list[dict], metric: str) -> dict[tuple[str, float], dict[str, float]]:
    """Mean and sample standard deviation (ddof=1, 0 for one seed) of `metric` per (strategy, budget)."""
    groups: dict[tuple[str, float], list[float]] = defaultdict(list)
    for r in records:
        if r.get(metric) is not None:
            groups[(r["strategy"], r["budget_percent"])].append(r[metric])
    out = {}
    for key, vals in groups.items():
        n = len(vals)
        mean = sum(vals) / n
        std = math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1)) if n > 1 else 0.0
        srt = sorted(vals)
        median = srt[n // 2] if n % 2 else (srt[n // 2 - 1] + srt[n // 2]) / 2
        out[key] = {"mean": mean, "std": std, "median": median, "n": n}
    return out


def sanity_checks(
    records: list[dict],
    masks: dict[tuple[str, float, int], torch.Tensor],
    baselines: dict[int, float],
    tol: float,
    n_overlap_test: int | None,
    metric: str,
) -> dict:
    """Checks reported with the results. `baselines` maps seed -> unmasked accuracy (same metric)."""
    bad_k = [
        key for key, m in masks.items()
        if int(m.sum().item()) != next(r["k"] for r in records if (r["strategy"], r["budget_percent"], r["seed"]) == key)
    ]
    full = [r for r in records if r["budget_percent"] == 100 and r.get(metric) is not None]
    base_mean = sum(baselines.values()) / len(baselines) if baselines else float("nan")
    diffs = {s: 0.0 for s in {r["strategy"] for r in full}}
    for r in full:
        diffs[r["strategy"]] = max(diffs[r["strategy"]], abs(r[metric] - baselines[r["seed"]]))
    return {
        "metric": metric,
        "all_hard_masks_keep_exactly_k": not bad_k,
        "n_masks_checked": len(masks),
        "budget_100_max_abs_diff_to_unmasked_baseline": diffs,
        "budget_100_within_tolerance": all(d <= tol for d in diffs.values()) if full else None,
        "tolerance": tol,
        "unmasked_baseline_mean": base_mean,
        "train_val_test_content_overlap": n_overlap_test,
        "no_selection_test_overlap": None if n_overlap_test is None else n_overlap_test == 0,
    }

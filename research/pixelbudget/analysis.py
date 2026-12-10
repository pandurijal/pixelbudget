"""Post-hoc analysis of a finished grid run: summary statistics, paired comparison, mask diagnostics,
consistency with v1 and a reproducibility comparison. Reads files only; trains nothing."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .config import Config
from .data import Split
from .evaluate import aggregate
from .plots import DETERMINISTIC_MASK, STRATEGIES
from .masks import anova_f_scores, variance_scores
from .stats import constant_fraction, expected_random_jaccard, pairwise_jaccard, paired_comparison


def _load_masks(path: Path) -> dict[tuple[str, float, int], np.ndarray]:
    z = np.load(path)
    out = {}
    for key in z.files:
        s, b, sd = key.split("|")
        out[(s, float(b), int(sd))] = z[key]
    return out


def _by_key(records: list[dict], metric: str) -> dict[tuple[str, float, int], float]:
    return {(r["strategy"], r["budget_percent"], r["seed"]): r[metric] for r in records}


def analyze(cfg: Config, split: Split, out: Path, v1_dir: Path | None, repro_dir: Path | None) -> None:
    res = json.loads((out / "results.json").read_text())
    metric, records = res["metric"], res["records"]
    masks = _load_masks(out / "masks.npz")
    budgets = sorted({r["budget_percent"] for r in records})
    seeds = sorted({r["seed"] for r in records})

    agg = aggregate(records, metric)
    summary = [{"strategy": s, "budget_percent": b, "mask_is_deterministic": s in DETERMINISTIC_MASK, **agg[(s, b)]}
               for s in STRATEGIES for b in budgets if (s, b) in agg]

    acc = _by_key(records, metric)
    paired = []
    for b in budgets:
        if b == 100:
            continue
        a = [acc[("learned", b, sd)] for sd in seeds]
        r = [acc[("random", b, sd)] for sd in seeds]
        paired.append({"budget_percent": b, "a": "learned", "b": "random",
                       **paired_comparison(a, r, cfg.bootstrap_resamples, cfg.bootstrap_seed)})

    always_zero = (split.x_train.max(dim=0).values == 0).numpy()
    var_px = variance_scores(split.x_train).numpy()
    f_px = anova_f_scores(split.x_train, split.y_train).numpy()
    diag = []
    for s in STRATEGIES:
        for b in budgets:
            ms = [m for (st, bb, _), m in sorted(masks.items()) if st == s and bb == b]
            if not ms:
                continue
            k = int(ms[0].sum())
            entry = {"strategy": s, "budget_percent": b, "k": k, "n_masks": len(ms),
                     "constant_pixel_fraction_of_kept_mean": float(np.mean([constant_fraction(m, always_zero) for m in ms])),
                     "n_distinct_masks": len({m.tobytes() for m in ms}),
                     "mean_train_variance_of_kept": float(np.mean([var_px[m.astype(bool)].mean() for m in ms])),
                     "mean_anova_f_of_kept": float(np.mean([f_px[m.astype(bool)].mean() for m in ms]))}
            if s in ("random", "learned") and 0 < k < 784:
                entry["jaccard_across_seeds"] = pairwise_jaccard(ms)
                entry["jaccard_expected_for_two_random_masks"] = expected_random_jaccard(k, 784)
            diag.append(entry)

    uni_vs_rand = []
    for b in budgets:
        if b == 100:
            continue
        u = acc[("uniform", b, seeds[0])]
        rs = [acc[("random", b, sd)] for sd in seeds]
        uni_vs_rand.append({"budget_percent": b, "uniform_test_acc": u, "random_seeds_above_uniform": int(sum(r > u for r in rs)),
                            "n_random_seeds": len(rs), "random_min": min(rs), "random_max": max(rs)})

    result = {"metric": metric, "uniform_vs_random_spread": uni_vs_rand, "seeds": len(seeds), "summary": summary, "learned_vs_random": paired,
              "mask_diagnostics": diag, "train_always_zero_pixels": int(always_zero.sum()),
              "deterministic_mask_strategies": sorted(DETERMINISTIC_MASK)}

    if v1_dir is not None:
        with open(v1_dir / "results.csv") as f:
            v1 = {(r["strategy"], float(r["budget_percent"]), int(r["seed"])): float(r[metric]) for r in csv.DictReader(f)}
        diffs = [abs(v1[k] - acc[k]) for k in v1 if k in acc]
        result["consistency_with_v1"] = {"n_compared": len(diffs), "n_missing": sum(k not in acc for k in v1),
                                         "max_abs_diff": max(diffs) if diffs else None, "identical": all(d == 0 for d in diffs)}

    if repro_dir is not None:
        other = json.loads((repro_dir / "results.json").read_text())
        common = sorted(set(_by_key(records, "val_acc")) & set(_by_key(other["records"], "val_acc")))
        va, vb = _by_key(records, "val_acc"), _by_key(other["records"], "val_acc")
        diffs = [abs(va[k] - vb[k]) for k in common]
        ma, mb = _load_masks(out / "masks.npz"), _load_masks(repro_dir / "masks.npz")
        result["reproducibility"] = {
            "compared_metric": "val_acc", "n_runs_compared": len(common),
            "max_abs_diff": max(diffs) if diffs else None, "all_identical": all(d == 0 for d in diffs),
            "n_masks_compared": len(set(ma) & set(mb)),
            "all_masks_identical": all(np.array_equal(ma[k], mb[k]) for k in set(ma) & set(mb))}

    (out / "analysis.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k in ("learned_vs_random", "consistency_with_v1", "reproducibility")}, indent=2))


def analyze_shuffle(out: Path, old_control: Path | None) -> None:
    """Summarise the two label-shuffle controls (real vs shuffled validation labels)."""
    from .plots import plot_shuffle_hist

    files = {"real validation labels": out / "shuffle_control_realval.json",
             "shuffled validation labels": out / "shuffle_control_shuffledval.json"}
    data = {k: json.loads(p.read_text()) for k, p in files.items()}
    first = next(iter(data.values()))
    share = np.asarray(first["test_class_share"])
    majority = first["majority_class_test_acc"]

    def key(r: dict) -> tuple[str, float, int]:
        return (r["strategy"], r["budget_percent"], r["seed"])

    groups: dict[tuple[str, float], dict[str, list[float]]] = {}
    summary = []
    for label, d in data.items():
        by: dict[tuple[str, float], list[dict]] = {}
        for r in d["records"]:
            by.setdefault((r["strategy"], r["budget_percent"]), []).append(r)
        for (s, b), rs in sorted(by.items()):
            accs = np.array([r["test_acc"] for r in rs])
            indep = np.array([float(np.dot(r["pred_fraction"], share)) for r in rs])  # accuracy if predictions were independent of the true class
            groups.setdefault((s, b), {})[label] = accs.tolist()
            flagged = []
            for r, a_, i_ in zip(rs, accs, indep):
                if a_ > majority + 0.01:
                    pf = np.asarray(r["pred_fraction"]); pc = np.asarray(r["per_class_acc"])
                    flagged.append({"seed": r["seed"], "test_acc": float(a_), "independence_baseline": float(i_),
                                    "top_predicted_classes": {int(c): round(float(pf[c]), 3) for c in np.argsort(-pf)[:3]},
                                    "best_true_class_acc": {int(c): round(float(pc[c]), 3) for c in np.argsort(-pc)[:3]}})
            summary.append({"labels": label, "strategy": s, "budget_percent": b, "n": len(rs),
                            "mean": float(accs.mean()), "median": float(np.median(accs)), "std": float(accs.std(ddof=1)),
                            "min": float(accs.min()), "max": float(accs.max()),
                            "runs_above_majority_by_1pt": len(flagged),
                            "mean_excess_over_independence": float((accs - indep).mean()),
                            "mean_max_predicted_class_fraction": float(np.mean([max(r["pred_fraction"]) for r in rs])),
                            "flagged_runs": flagged})
    a_, b_ = (data[k]["records"] for k in files)
    ra, rb = {key(r): r["test_acc"] for r in a_}, {key(r): r["test_acc"] for r in b_}
    result = {"majority_class_test_acc": majority, "majority_train_class": first["majority_train_class"],
              "test_class_share": first["test_class_share"], "summary": summary,
              "real_vs_shuffled_validation": {"n_compared": len(ra), "max_abs_test_acc_diff": max(abs(ra[k] - rb[k]) for k in ra),
                                              "identical": all(ra[k] == rb[k] for k in ra)}}
    if old_control is not None and old_control.exists():
        old = json.loads(old_control.read_text())["records"]
        diffs = [abs(r["test_acc"] - ra[("learned", r["budget_percent"], r["seed"])]) for r in old if ("learned", r["budget_percent"], r["seed"]) in ra]
        result["agreement_with_step_1b_control_learned"] = {"n_compared": len(diffs), "max_abs_diff": max(diffs) if diffs else None}
    (out / "shuffle_analysis.json").write_text(json.dumps(result, indent=2))
    plot_shuffle_hist(groups, majority, out / "shuffle_control.png")
    print(json.dumps({k: v for k, v in result.items() if k != "summary"}, indent=2))

// Every number on the page comes from the JSON files in src/data/, which
// `python -m pixelbudget.web_data` copies out of research/results/.
import results from "@/data/results.json";
import shuffle from "@/data/shuffle.json";
import examples from "@/data/examples.json";
import selectionFrequency from "@/data/selection_frequency.json";

export type StrategyId = "random" | "uniform" | "variance" | "anova" | "l1" | "learned";
export type SettingId = "shared" | "per_strategy";

export const STRATEGIES: { id: StrategyId; label: string; short: string }[] = [
  { id: "random", label: "Random", short: "Random pixels, redrawn for every seed" },
  { id: "uniform", label: "Uniform", short: "A regular grid of pixels" },
  { id: "variance", label: "Variance", short: "Pixels whose brightness varies most across the training images" },
  { id: "anova", label: "ANOVA", short: "Pixels with the highest ANOVA F-score between the ten digits" },
  { id: "l1", label: "L1", short: "Pixels kept by an L1-penalised logistic regression" },
  { id: "learned", label: "Learned", short: "Pixels chosen jointly with the classifier" },
];

export type Row = {
  strategy: StrategyId;
  budget_percent: number;
  mean: number;
  std: number;
  median: number;
  n: number;
  mask_is_deterministic?: boolean;
};

export const D = results as unknown as {
  seeds: number;
  val_size: number;
  shared_settings: { hidden: number; epochs: number; lr: number };
  learned_settings: { penalty: number; temp_end: number };
  unmasked_baseline_mean_test_acc: number;
  deterministic_mask_strategies: StrategyId[];
  shared: Row[];
  per_strategy: Row[];
  per_strategy_settings: Record<StrategyId, { lr: number; epochs: number }>;
  per_strategy_tuning: { budgets_percent: number[]; seeds: number; selection_set: string };
  learned_vs_random: { budget_percent: number; mean_diff: number; ci95_low: number; ci95_high: number; a_wins: number; n_seeds: number }[];
  sensitivity_learned: { budget_percent: number; n_cells: number; min_test_acc: number; max_test_acc: number }[];
};

export const SHUFFLE = shuffle as unknown as {
  majority_class: number;
  majority_class_test_acc: number;
  real_vs_shuffled_validation_identical: boolean;
  summary: {
    strategy: StrategyId;
    budget_percent: number;
    n: number;
    mean: number;
    median: number;
    min: number;
    max: number;
    runs_above_majority_by_1pt: number;
    mean_max_predicted_class_fraction: number;
  }[];
};

export type ExampleResult = { strategy: StrategyId; budget_percent: number; k: number; predictions: number[]; confidences: number[] };
export const EX = examples as unknown as {
  note: string;
  test_indices: number[];
  labels: number[];
  images_0_255: number[][];
  kept_pixels: Record<string, number[]>;
  results: ExampleResult[];
};

export const FREQ = selectionFrequency as unknown as Record<string, { n_masks: number; freq: number[] }>;

export const budgets = (rows: Row[]) => [...new Set(rows.map((r) => r.budget_percent))].sort((a, b) => a - b);
export const get = (rows: Row[], s: StrategyId, b: number) => rows.find((r) => r.strategy === s && r.budget_percent === b);
export const pct = (x: number, d = 1) => (x * 100).toFixed(d);

export const NON_LEARNED = STRATEGIES.filter((s) => s.id !== "learned").map((s) => s.id);

/** Learned versus the best non-learned strategy at every budget below 100%. */
export function gaps(rows: Row[]) {
  return budgets(rows)
    .filter((b) => b < 100)
    .map((b) => {
      const learned = get(rows, "learned", b)!;
      const best = NON_LEARNED.map((s) => get(rows, s, b)!).reduce((a, c) => (c.mean > a.mean ? c : a));
      return { budget: b, learned, best, gapPoints: (learned.mean - best.mean) * 100 };
    });
}

export const label = (s: StrategyId) => STRATEGIES.find((x) => x.id === s)!.label;

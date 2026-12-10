import N from "@/data/noise.json";

const BASE = process.env.NEXT_PUBLIC_BASE_PATH ?? "";
const NAMES: Record<string, string> = { anova: "ANOVA", l1: "L1", variance: "variance", uniform: "uniform", random: "random" };
const BUDGETS = [1, 2, 5, 10, 25];
const ROWS = [
  { label: "No noise", scenario: "clean_train", sigma: 0 },
  ...[0.1, 0.3, 0.5].map((s) => ({ label: `(a) sigma ${s}`, scenario: "clean_train", sigma: s })),
  ...[0.1, 0.3, 0.5].map((s) => ({ label: `(b) sigma ${s}`, scenario: "noise_train", sigma: s })),
];
const FIGURES = [
  { file: "accuracy_vs_budget", w: 1848, h: 924, alt: "Test accuracy against pixel budget for each noise level, trained clean (top) and trained with noise (bottom).", caption: "Accuracy against pixel budget." },
  { file: "accuracy_vs_sigma", w: 2030, h: 924, alt: "Test accuracy against noise level for each pixel budget, trained clean (top) and trained with noise (bottom).", caption: "Accuracy against noise level." },
  { file: "masks_clean_vs_noise", w: 1078, h: 983, alt: "Heatmaps of how often each pixel is kept by the learned mask, trained clean and trained with three noise levels.", caption: "Learned masks over the seeds: trained clean (top row) and with noise." },
];

function cell(scenario: string, sigma: number, budget: number) {
  const r = N.vs_best_baseline.find((c) => c.scenario === scenario && c.sigma === sigma && c.budget_percent === budget)!;
  const unclear = r.ci95_low <= 0 && r.ci95_high >= 0;
  return (
    <td key={budget}>
      {r.mean_diff > 0 ? "+" : ""}{r.mean_diff.toFixed(1)} ({NAMES[r.learned_minus.split(":")[1]]}){unclear ? " ≈" : ""}
    </td>
  );
}

export default function Noise() {
  return (
    <section aria-labelledby="h-noise">
      <h2 id="h-noise">What if the kept pixels are noisy?</h2>
      <p>
        Gaussian noise (standard deviation sigma, pixels between 0 and 1, no clipping) is added to the kept pixels only. In (a) the mask and classifier are trained clean and tested with noise. In (b) they are trained with the same noise as in the test. {N.seeds} seeds each.
      </p>
      <div className="tablewrap">
        <table className="data">
          <caption>Learned minus the best other strategy, in accuracy points</caption>
          <thead><tr><th scope="col">Setting</th>{BUDGETS.map((b) => <th scope="col" key={b}>{b}%</th>)}</tr></thead>
          <tbody>
            {ROWS.map((r) => (
              <tr key={r.label}><th scope="row">{r.label}</th>{BUDGETS.map((b) => cell(r.scenario, r.sigma, b))}</tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="small muted">In brackets: the other strategy with the highest mean in that cell. A negative number means it beat the learned mask. ≈ marks a 95% interval that includes 0.</p>
      <ul className="limits">
        <li>Without noise, the learned mask is above every other strategy at every budget, by 12.3 points at 2% but only 0.2 at 25%.</li>
        <li>Trained clean and tested with noise, that lead does not hold at larger budgets: it falls behind L1 or variance at sigma 0.3 (10% and 25%) and sigma 0.5 (5% to 25%), by up to 9.5 points.</li>
        <li>Trained with noise, it is ahead at 2% to 25%, but not at 1% with sigma 0.3 or 0.5.</li>
        <li>Much of this comes from training the classifier with noise. The clean mask with a noise-trained classifier beats the noise-trained mask at 1% and 2% for sigma 0.3 and above (by up to 4.7 points); at 5% and above the noise-trained mask adds at most 1.7 points.</li>
        <li>This does not show that learned masks are robust to noise in general, that learning the mask with noise is always better, or anything about other images, other kinds of noise or real sensors.</li>
      </ul>
      {FIGURES.map((f) => (
        <figure className="noisefig" key={f.file}>
          <a href={`${BASE}/noise/${f.file}.png`}>
            <img src={`${BASE}/noise/${f.file}.png`} alt={f.alt} width={f.w} height={f.h} loading="lazy" />
          </a>
          <figcaption className="small muted">{f.caption} Open the image for full size.</figcaption>
        </figure>
      ))}
    </section>
  );
}

import { D, gaps, label, pct } from "@/lib/data";

/** The written takeaways. Every number is computed from the results files. */
export default function Claims() {
  const g = gaps(D.shared);
  const ps = gaps(D.per_strategy);
  const low = g.filter((x) => x.budget <= 5);
  const mid = g.filter((x) => x.budget > 5 && x.budget <= 10);
  const high = g.filter((x) => x.budget > 10);
  const allAhead = g.every((x) => x.gapPoints > 0);
  const lo = Math.round(Math.min(...low.map((x) => x.gapPoints)));
  const hi = Math.round(Math.max(...low.map((x) => x.gapPoints)));
  const vr = D.learned_vs_random;
  const allWins = vr.every((r) => r.a_wins === r.n_seeds);
  const s1 = D.sensitivity_learned.find((s) => s.budget_percent === 1)!;
  const s10 = D.sensitivity_learned.find((s) => s.budget_percent === 10)!;
  const ps1 = ps.find((x) => x.budget === 1)!;
  const g1 = g.find((x) => x.budget === 1)!;
  const h = high[0];
  return (
    <ul className="claims">
      <li>
        <strong>{allAhead ? "Learned is ahead of every other strategy at every budget below 100%" : "Learned is not ahead at every budget; see the table"}</strong>{" "}
        (shared settings, mean over {D.seeds} seeds).{" "}
        {allWins && <>Against random masks it wins in {vr[0].n_seeds} of {vr[0].n_seeds} seeds at every budget.</>}
      </li>
      <li>
        At {low.map((x) => `${x.budget}%`).join(", ").replace(/, (\d+%)$/, " and $1")} it beats the <em>best non-learned</em> strategy by about {lo} to {hi} points ({low.map((x) => `${x.gapPoints.toFixed(1)} at ${x.budget}%, against ${label(x.best.strategy)}`).join("; ")}).
        The 1% result is the least stable: with other penalty, temperature and epoch settings, learned test accuracy at 1% ranged from {pct(s1.min_test_acc)}% to {pct(s1.max_test_acc)}% across {s1.n_cells} settings (at 10%: {pct(s10.min_test_acc)}% to {pct(s10.max_test_acc)}%).
        With per-strategy lr and epochs the 1% lead is {ps1.gapPoints.toFixed(1)} points instead of {g1.gapPoints.toFixed(1)}.
      </li>
      {mid.map((x) => (
        <li key={x.budget}>At {x.budget}% the lead is about {Math.round(x.gapPoints)} points ({x.gapPoints.toFixed(1)}, against {label(x.best.strategy)}).</li>
      ))}
      {h && (
        <li>At {h.budget}% the difference is {h.gapPoints.toFixed(1)} points against {label(h.best.strategy)}, about the size of the seed-to-seed standard deviation ({pct(h.learned.std)} points), so I do not read it as meaningful.</li>
      )}
      <li>The best non-learned strategy changes with the budget: {g.map((x) => `${label(x.best.strategy)} at ${x.budget}%`).join(", ")}. Much of the benefit of choosing pixels from data is available without learning the mask.</li>
    </ul>
  );
}

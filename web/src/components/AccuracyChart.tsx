"use client";
import { D, STRATEGIES, budgets, gaps, get, pct, type Row, type StrategyId } from "@/lib/data";

export const COLORS: Record<StrategyId, string> = {
  random: "var(--c-random)", uniform: "var(--c-uniform)", variance: "var(--c-variance)", anova: "var(--c-anova)", l1: "var(--c-l1)", learned: "var(--c-learned)",
};
export const DASH: Record<StrategyId, string | undefined> = { random: "2 4", uniform: "6 3", variance: undefined, anova: "9 3 2 3", l1: undefined, learned: undefined };

const W = 760, H = 420, M = { l: 54, r: 20, t: 16, b: 50 };
const YMIN = 20, YMAX = 100;

function Marker({ s, x, y, r }: { s: StrategyId; x: number; y: number; r: number }) {
  const c = COLORS[s];
  switch (s) {
    case "random": return <circle cx={x} cy={y} r={r} fill="var(--card)" stroke={c} strokeWidth={2} />;
    case "uniform": return <rect x={x - r} y={y - r} width={2 * r} height={2 * r} fill={c} />;
    case "variance": return <path d={`M${x} ${y - r - 1}L${x + r + 1} ${y}L${x} ${y + r + 1}L${x - r - 1} ${y}Z`} fill={c} />;
    case "anova": return <path d={`M${x} ${y - r - 1}L${x + r + 1} ${y + r}L${x - r - 1} ${y + r}Z`} fill={c} />;
    case "l1": return <path d={`M${x - r - 1} ${y - r}L${x + r + 1} ${y - r}L${x} ${y + r + 1}Z`} fill={c} />;
    default: return <circle cx={x} cy={y} r={r + 1.5} fill={c} />;
  }
}

export default function AccuracyChart({ rows, activeBudget, activeStrategy }: { rows: Row[]; activeBudget: number; activeStrategy: StrategyId }) {
  const bs = budgets(rows);
  const lx = (b: number) => M.l + (Math.log(b) / Math.log(100)) * (W - M.l - M.r);
  const ly = (v: number) => M.t + (1 - (v * 100 - YMIN) / (YMAX - YMIN)) * (H - M.t - M.b);
  const g = gaps(rows);
  const order: StrategyId[] = ["random", "uniform", "variance", "anova", "l1", "learned"];
  const base = D.unmasked_baseline_mean_test_acc;
  const ax = lx(activeBudget);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-labelledby="chart-title chart-desc" className="chart">
      <title id="chart-title">Test accuracy against pixel budget for six strategies</title>
      <desc id="chart-desc">Line chart, budgets from 1 to 100 percent on a log axis, test accuracy from 20 to 100 percent. The learned strategy is highest at every budget below 100 percent. The same numbers are in the table below.</desc>
      <rect x={ax - 22} y={M.t} width={44} height={H - M.t - M.b} className="band" />
      {[20, 40, 60, 80, 100].map((v) => (
        <g key={v}>
          <line x1={M.l} x2={W - M.r} y1={ly(v / 100)} y2={ly(v / 100)} className="grid" />
          <text x={M.l - 8} y={ly(v / 100) + 4} textAnchor="end" className="tick">{v}%</text>
        </g>
      ))}
      {[1, 2, 5, 10, 25, 100].map((b) => (
        <text key={b} x={lx(b)} y={H - M.b + 18} textAnchor="middle" className={`tick ${b === activeBudget ? "act" : ""}`}>{b}%</text>
      ))}
      <text x={(M.l + W - M.r) / 2} y={H - 8} textAnchor="middle" className="axis">Pixel budget (share of 784 pixels, log scale)</text>
      <text transform={`translate(14 ${(M.t + H - M.b) / 2}) rotate(-90)`} textAnchor="middle" className="axis">Test accuracy</text>
      <line x1={M.l} x2={W - M.r} y1={ly(base)} y2={ly(base)} className="ref" />
      <text x={W - M.r - 4} y={ly(base) - 5} textAnchor="end" className="tick">all 784 pixels: {pct(base)}%</text>
      {order.map((s) => {
        const pts = bs.map((b) => ({ b, r: get(rows, s, b)! })).filter((p) => p.r);
        const d = pts.map((p, i) => `${i ? "L" : "M"}${lx(p.b).toFixed(1)} ${ly(p.r.mean).toFixed(1)}`).join("");
        const on = s === activeStrategy, learned = s === "learned";
        return (
          <g key={s} opacity={on || learned ? 1 : 0.5}>
            <path d={d} fill="none" stroke={COLORS[s]} strokeWidth={learned ? 3.5 : on ? 3 : 1.6} strokeDasharray={DASH[s]} />
            {pts.map((p) => (
              <g key={p.b}>
                <line x1={lx(p.b)} x2={lx(p.b)} y1={ly(p.r.mean - p.r.std)} y2={ly(p.r.mean + p.r.std)} stroke={COLORS[s]} strokeWidth={1.5} />
                <Marker s={s} x={lx(p.b)} y={ly(p.r.mean)} r={on ? 5 : 4} />
              </g>
            ))}
          </g>
        );
      })}
      {g.map((x) => {
        const r = get(rows, x.best.strategy, x.budget)!;
        return <circle key={x.budget} cx={lx(x.budget)} cy={ly(r.mean)} r={10} fill="none" stroke="var(--fg)" strokeWidth={1.5} strokeDasharray="3 2" />;
      })}
    </svg>
  );
}

export function Legend() {
  const det = new Set(D.deterministic_mask_strategies);
  return (
    <ul className="legend" aria-label="Legend">
      {STRATEGIES.map((s) => (
        <li key={s.id} className={s.id === "learned" ? "strong" : ""}>
          <svg width="34" height="12" aria-hidden="true"><line x1="0" x2="34" y1="6" y2="6" stroke={COLORS[s.id]} strokeWidth={s.id === "learned" ? 3.5 : 1.8} strokeDasharray={DASH[s.id]} /></svg>
          {s.label}{det.has(s.id) ? " *" : ""}
        </li>
      ))}
    </ul>
  );
}

"use client";
import { useRef, useState } from "react";
import AccuracyChart, { Legend } from "./AccuracyChart";
import Claims from "./Claims";
import Heatmap from "./Heatmap";
import Playground from "./Playground";
import { D, EX, FREQ, STRATEGIES, budgets, gaps, get, label, pct, type SettingId, type StrategyId } from "@/lib/data";

const BUDGETS = [...new Set(EX.results.map((r) => r.budget_percent))].sort((a, b) => a - b);
const K: Record<number, number> = Object.fromEntries(EX.results.map((r) => [r.budget_percent, r.k]));

function MaskView({ strategy, budget }: { strategy: StrategyId; budget: number }) {
  const f = FREQ[`${strategy}|${budget}`];
  const det = D.deterministic_mask_strategies.includes(strategy);
  if (!f) return null;
  const total = f.freq.reduce((a, c) => a + c, 0);
  let centre = 0;
  for (let r = 7; r < 21; r++) for (let c = 7; c < 21; c++) centre += f.freq[r * 28 + c];
  const share = Math.round((centre / total) * 100);
  const alt = budget === 100
    ? "All 784 pixels are kept."
    : `${label(strategy)} mask at ${budget} percent budget, ${det ? "identical in every run" : `how often each pixel was kept across ${f.n_masks} seeds`}. ${share} percent of the kept pixels fall in the central 14 by 14 square, which covers 25 percent of the image.`;
  return (
    <div className="maskview">
      <Heatmap freq={f.freq} label={alt} />
      <p className="small muted">
        {label(strategy)} at {budget}%: {budget === 100 ? "everything is kept" : det ? `the same ${K[budget]} pixels in every run` : `bright = kept in more of the ${f.n_masks} runs`}. {budget < 100 && <>{share}% of the kept pixels are in the central square.</>}
      </p>
    </div>
  );
}

function Readout({ strategy, budget, setting }: { strategy: StrategyId; budget: number; setting: SettingId }) {
  const rows = setting === "shared" ? D.shared : D.per_strategy;
  const r = get(rows, strategy, budget);
  const g = gaps(rows).find((x) => x.budget === budget);
  if (!r) return <div className="readout"><p className="muted">Not run at {budget}% in this setting.</p></div>;
  return (
    <div className="readout" aria-live="polite">
      <div className="big-num">{pct(r.mean)}<small>%</small></div>
      <div>
        <div><strong>{label(strategy)}</strong> at {budget}% ({K[budget]} pixels)</div>
        <div className="muted small">test accuracy, ±{pct(r.std)} over {r.n} seeds</div>
        {g ? (
          <div className="small">
            Learned {pct(g.learned.mean)}% · best non-learned {label(g.best.strategy)} {pct(g.best.mean)}% · gap <strong>{g.gapPoints >= 0 ? "+" : ""}{g.gapPoints.toFixed(1)}</strong> pts
          </div>
        ) : (
          <div className="small muted">All strategies see every pixel here, so they are equal by construction.</div>
        )}
      </div>
    </div>
  );
}

type Learn = { id: string; title: string; node: React.ReactNode };

export default function Lab({ learn }: { learn: Learn[] }) {
  const [tab, setTab] = useState("numbers");
  const tabRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const [bi, setBi] = useState(BUDGETS.indexOf(5));
  const [strategy, setStrategy] = useState<StrategyId>("learned");
  const [setting, setSetting] = useState<SettingId>("shared");
  const refs = useRef<Record<string, HTMLButtonElement | null>>({});
  const budget = BUDGETS[bi];
  const rows = setting === "shared" ? D.shared : D.per_strategy;
  const bs = budgets(rows);
  const g = gaps(rows);
  const sh = D.shared_settings;
  const ps = D.per_strategy_settings;

  const onTabKey = (e: React.KeyboardEvent, i: number) => {
    const n = STRATEGIES.length;
    const j = e.key === "ArrowRight" ? (i + 1) % n : e.key === "ArrowLeft" ? (i - 1 + n) % n : e.key === "Home" ? 0 : e.key === "End" ? n - 1 : -1;
    if (j < 0) return;
    e.preventDefault();
    setStrategy(STRATEGIES[j].id);
    refs.current[STRATEGIES[j].id]?.focus();
  };

  return (
    <>
      <div className="controls">
        <div className="slider">
          <label htmlFor="budget">Budget: <strong>{budget}%</strong> <span className="muted">({K[budget]} of 784 pixels)</span></label>
          <input id="budget" type="range" min={0} max={BUDGETS.length - 1} step={1} value={bi} onChange={(e) => setBi(Number(e.target.value))} aria-valuetext={`${budget} percent, ${K[budget]} pixels`} />
          <div className="ticks" aria-hidden="true">{BUDGETS.map((b) => <span key={b}>{b}%</span>)}</div>
        </div>
        <div role="tablist" aria-label="Strategy" className="tabs">
          {STRATEGIES.map((s, i) => (
            <button
              key={s.id}
              ref={(el) => { refs.current[s.id] = el; }}
              role="tab"
              aria-selected={strategy === s.id}
              tabIndex={strategy === s.id ? 0 : -1}
              title={s.short}
              className={`tab ${strategy === s.id ? "on" : ""} ${s.id === "learned" ? "learned" : ""}`}
              onClick={() => setStrategy(s.id)}
              onKeyDown={(e) => onTabKey(e, i)}
            >
              {s.label}
            </button>
          ))}
        </div>
      </div>

      <div className="labgrid">
        <Playground budget={budget} strategy={strategy} />
        <div className="side">
          <div className="card">
            <Readout strategy={strategy} budget={budget} setting={setting} />
          </div>
          <div className="card">
            <AccuracyChart rows={rows} activeBudget={budget} activeStrategy={strategy} />
            <Legend />
            <p className="small muted">Mean over {D.seeds} seeds, bars ±1 std. Dashed rings: best non-learned. * deterministic mask ({D.deterministic_mask_strategies.map(label).join(", ")}): bars reflect only classifier initialisation.</p>
          </div>
          <div className="card"><MaskView strategy={strategy} budget={budget} /></div>
        </div>
      </div>

      <div className="card learn">
        <div role="tablist" aria-label="More" className="tabs">
          {[{ id: "numbers", title: "The numbers" }, ...learn].map((t, i, all) => (
            <button
              key={t.id}
              ref={(el) => { tabRefs.current[t.id] = el; }}
              role="tab"
              id={`learn-${t.id}`}
              aria-selected={tab === t.id}
              aria-controls={`learn-panel-${t.id}`}
              tabIndex={tab === t.id ? 0 : -1}
              className={`tab ${tab === t.id ? "on" : ""}`}
              onClick={() => setTab(t.id)}
              onKeyDown={(e) => {
                const n = all.length;
                const j = e.key === "ArrowRight" ? (i + 1) % n : e.key === "ArrowLeft" ? (i - 1 + n) % n : -1;
                if (j < 0) return;
                e.preventDefault();
                setTab(all[j].id);
                tabRefs.current[all[j].id]?.focus();
              }}
            >
              {t.title}
            </button>
          ))}
        </div>
      <div role="tabpanel" id="learn-panel-numbers" aria-labelledby="learn-numbers" hidden={tab !== "numbers"}>
        <div className="seg" role="radiogroup" aria-label="Training settings">
          <button role="radio" aria-checked={setting === "shared"} className={setting === "shared" ? "on" : ""} onClick={() => setSetting("shared")}>Shared settings (headline)</button>
          <button role="radio" aria-checked={setting === "per_strategy"} className={setting === "per_strategy" ? "on" : ""} onClick={() => setSetting("per_strategy")}>Per-strategy lr and epochs (secondary)</button>
        </div>
        <p className="muted small">
          {setting === "shared" ? (
            <>Every strategy trains the same {sh.hidden}-unit network, learning rate {sh.lr}, {sh.epochs} epochs. This also drives the chart above.</>
          ) : (
            <>
              Learning rate and epochs picked per strategy on validation at {D.per_strategy_tuning.budgets_percent.join(", ")}% ({D.per_strategy_tuning.seeds} seeds). Every strategy picked{" "}
              {[...new Set(Object.values(ps).map((v) => `learning rate ${v.lr}, ${v.epochs} epochs`))].join(" / ")}, the edge of the grid. No 100% run here. This also drives the chart above.
            </>
          )}
        </p>
        <div className="tablewrap">
          <table className="data">
            <caption>Test accuracy (%), mean ± std over {D.seeds} seeds. Best non-learned in italics.</caption>
            <thead>
              <tr>
                <th scope="col">Budget</th>
                {STRATEGIES.map((s) => <th scope="col" key={s.id}>{s.label}</th>)}
                <th scope="col">Learned minus best non-learned</th>
              </tr>
            </thead>
            <tbody>
              {bs.map((b) => {
                const gp = g.find((x) => x.budget === b);
                return (
                  <tr key={b} className={b === budget ? "sel" : ""}>
                    <th scope="row">{b}% ({K[b]} px)</th>
                    {STRATEGIES.map((s) => {
                      const r = get(rows, s.id, b)!;
                      return (
                        <td key={s.id} className={`${s.id === "learned" ? "L" : ""} ${gp && gp.best.strategy === s.id ? "best" : ""}`}>
                          {pct(r.mean)} ± {pct(r.std)}
                        </td>
                      );
                    })}
                    <td>{gp ? `${gp.gapPoints >= 0 ? "+" : ""}${gp.gapPoints.toFixed(1)} pts (vs ${label(gp.best.strategy)})` : "equal by construction"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <h3>What the numbers say</h3>
        <Claims />
      </div>
      {learn.map((l) => (
        <div key={l.id} role="tabpanel" id={`learn-panel-${l.id}`} aria-labelledby={`learn-${l.id}`} hidden={tab !== l.id} className="learnpanel">{l.node}</div>
      ))}
      </div>
    </>
  );
}

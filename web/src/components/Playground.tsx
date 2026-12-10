"use client";
import { useEffect, useMemo, useRef, useState } from "react";
import PixelCanvas from "./PixelCanvas";
import DrawPad from "./DrawPad";
import { EX, STRATEGIES, label, pct, type StrategyId } from "@/lib/data";
import { canvasToMnist } from "@/lib/preprocess";
import { predictProbs } from "@/lib/model";

type Mode = "look" | "guess" | "draw";
const MODES: { id: Mode; name: string }[] = [
  { id: "draw", name: "Draw" },
  { id: "guess", name: "Guess" },
  { id: "look", name: "Look" },
];

const keptSet = (s: StrategyId, b: number) => new Set(EX.kept_pixels[`${s}|${b}`]);
const result = (s: StrategyId, b: number) => EX.results.find((r) => r.strategy === s && r.budget_percent === b)!;

function useRovingTabs<T extends string>(ids: T[], value: T, set: (v: T) => void) {
  const refs = useRef<Record<string, HTMLButtonElement | null>>({});
  const onKey = (e: React.KeyboardEvent, i: number) => {
    const n = ids.length;
    const j = e.key === "ArrowRight" ? (i + 1) % n : e.key === "ArrowLeft" ? (i - 1 + n) % n : e.key === "Home" ? 0 : e.key === "End" ? n - 1 : -1;
    if (j < 0) return;
    e.preventDefault();
    set(ids[j]);
    refs.current[ids[j]]?.focus();
  };
  return { refs, onKey, value };
}

/* ---------- Look ---------- */
function Look({ budget, strategy }: { budget: number; strategy: StrategyId }) {
  const [digit, setDigit] = useState(0);
  const res = result(strategy, budget);
  const kept = useMemo(() => keptSet(strategy, budget), [strategy, budget]);
  const truth = EX.labels[digit], pred = res.predictions[digit], conf = res.confidences[digit];
  return (
    <div>
      <div className="thumbs" role="radiogroup" aria-label="Test digit">
        {EX.images_0_255.map((img, i) => (
          <button key={i} role="radio" aria-checked={digit === i} aria-label={`Example ${i + 1}, a handwritten ${EX.labels[i]}`} className={digit === i ? "thumb on" : "thumb"} onClick={() => setDigit(i)}>
            <PixelCanvas pixels={img} label="" />
          </button>
        ))}
      </div>
      <div className="views">
        <figure>
          <PixelCanvas pixels={EX.images_0_255[digit]} label={`Original test digit, a handwritten ${truth}`} className="big" />
          <figcaption>Original</figcaption>
        </figure>
        <figure>
          <PixelCanvas pixels={EX.images_0_255[digit]} kept={kept} label={`The same digit seen through the ${strategy} mask with ${res.k} kept pixels`} className="big" />
          <figcaption>Kept: {res.k} px</figcaption>
        </figure>
        <div className="verdict" aria-live="polite">
          <div className="k">Prediction</div>
          <div className={`v ${pred === truth ? "ok" : "bad"}`}>{pred}</div>
          <div className="v2">{pct(conf, 0)}% sure</div>
          <div className="k">True digit</div>
          <div className="v2">{truth}</div>
        </div>
      </div>
      <table className="mini">
        <caption>Same digit, every strategy at {budget}%</caption>
        <tbody>
          {STRATEGIES.map((s) => {
            const r = result(s.id, budget), p = r.predictions[digit];
            return (
              <tr key={s.id} className={s.id === strategy ? "sel" : ""}>
                <th scope="row">{s.label}</th>
                <td className={p === truth ? "ok" : "bad"}>{p} {p === truth ? "✓" : "✗"}</td>
                <td>{pct(r.confidences[digit], 0)}%</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

/* ---------- Guess ---------- */
type Round = { idx: number; guess: number; pred: number; conf: number; strategy: StrategyId; budget: number };

function Guess({ budget, strategy }: { budget: number; strategy: StrategyId }) {
  const [order, setOrder] = useState<number[]>(() => EX.labels.map((_, i) => i));
  const [pos, setPos] = useState(0);
  const [rounds, setRounds] = useState<Round[]>([]);
  const [shown, setShown] = useState<Round | null>(null);
  const nextBtn = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    const o = EX.labels.map((_, i) => i);
    for (let i = o.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [o[i], o[j]] = [o[j], o[i]];
    }
    setOrder(o);
  }, []);

  const idx = order[pos % order.length];
  const kept = useMemo(() => keptSet(strategy, budget), [strategy, budget]);
  const truth = EX.labels[idx];
  const you = rounds.filter((r) => r.guess === EX.labels[r.idx]).length;
  const model = rounds.filter((r) => r.pred === EX.labels[r.idx]).length;

  const guess = (g: number) => {
    if (shown) return;
    const r = result(strategy, budget);
    const round: Round = { idx, guess: g, pred: r.predictions[idx], conf: r.confidences[idx], strategy, budget };
    setRounds((x) => [...x, round]);
    setShown(round);
    setTimeout(() => nextBtn.current?.focus(), 0);
  };
  const next = () => {
    setShown(null);
    setPos((p) => p + 1);
  };

  return (
    <div className="guess">
      <div className="views">
        <figure>
          <PixelCanvas pixels={EX.images_0_255[idx]} kept={kept} label={`A digit seen through ${label(strategy)} at ${budget} percent budget. Guess which digit it is.`} className="big" />
          <figcaption>{label(strategy)}, {budget}%: what the sensor keeps</figcaption>
        </figure>
        <div>
          <div className="legend-title" id="guess-title">Which digit is it?</div>
          <div className="digits" role="group" aria-labelledby="guess-title">
            {Array.from({ length: 10 }, (_, d) => (
              <button key={d} className="btn digit" disabled={!!shown} onClick={() => guess(d)}>{d}</button>
            ))}
          </div>
          <div aria-live="polite" className="reveal">
            {shown ? (
              <>
                <p>
                  Answer: <strong>{EX.labels[shown.idx]}</strong>. You said <strong className={shown.guess === EX.labels[shown.idx] ? "ok" : "bad"}>{shown.guess}</strong>; the {label(shown.strategy)} model at {shown.budget}% said{" "}
                  <strong className={shown.pred === EX.labels[shown.idx] ? "ok" : "bad"}>{shown.pred}</strong> ({pct(shown.conf, 0)}% sure).
                </p>
                <button ref={nextBtn} className="btn primary" onClick={next}>Next digit</button>
              </>
            ) : (
              <p className="muted">Pick a digit. Change the budget or the strategy above to make it easier or harder.</p>
            )}
          </div>
          <p className="score">You {you}/{rounds.length} · Model {model}/{rounds.length}</p>
        </div>
      </div>
    </div>
  );
}

/* ---------- Draw ---------- */
type Probs = Partial<Record<StrategyId, number[]>>;

function Draw({ budget, strategy }: { budget: number; strategy: StrategyId }) {
  const [img, setImg] = useState<Float32Array | null>(null);
  const [probs, setProbs] = useState<Probs>({});
  const [state, setState] = useState<"idle" | "loading" | "ready" | "error">("idle");
  const seq = useRef(0);
  const kept = useMemo(() => keptSet(strategy, budget), [strategy, budget]);

  useEffect(() => {
    if (!img) {
      setProbs({});
      setState("idle");
      return;
    }
    const my = ++seq.current;
    setState("loading");
    Promise.all(STRATEGIES.map(async (s) => [s.id, await predictProbs(s.id, budget, img)] as const))
      .then((entries) => {
        if (my !== seq.current) return;
        setProbs(Object.fromEntries(entries));
        setState("ready");
      })
      .catch(() => my === seq.current && setState("error"));
  }, [img, budget]);

  const p = probs[strategy];
  const top = p ? p.indexOf(Math.max(...p)) : -1;
  const pix255 = useMemo(() => (img ? Array.from(img, (v) => v * 255) : new Array(784).fill(0)), [img]);

  return (
    <div className="views draw">
      <div>
        <DrawPad onChange={(c) => setImg(c ? canvasToMnist(c) : null)} />
        <p className="muted small">Mouse, pen or touch. Runs in your browser; nothing is uploaded.</p>
      </div>
      <figure>
        <PixelCanvas pixels={pix255} kept={img ? kept : null} label={img ? `Your drawing as the ${strategy} mask at ${budget} percent sees it` : "Your drawing will appear here"} className="big" />
        <figcaption>As the sensor sees it</figcaption>
      </figure>
      <div aria-live="polite">
        {state === "idle" && <p className="muted">Draw a digit to get a prediction.</p>}
        {state === "loading" && !p && <p className="muted">Loading the model (about 15 MB, once)…</p>}
        {state === "error" && <p className="bad">The model could not be loaded.</p>}
        {p && (
          <>
            <div className="k">{label(strategy)} model says</div>
            <div className="v big">{top}</div>
            <div className="bars" role="img" aria-label={`Probabilities per digit: ${p.map((v, d) => `${d}: ${pct(v, 0)}%`).join(", ")}`}>
              {p.map((v, d) => (
                <div key={d} className={`bar ${d === top ? "top" : ""}`}>
                  <span style={{ height: `${Math.max(2, v * 100)}%` }} />
                  <em>{d}</em>
                </div>
              ))}
            </div>
            <table className="mini">
              <caption>All strategies at {budget}%</caption>
              <tbody>
                {STRATEGIES.map((s) => {
                  const q = probs[s.id];
                  const t = q ? q.indexOf(Math.max(...q)) : -1;
                  return (
                    <tr key={s.id} className={s.id === strategy ? "sel" : ""}>
                      <th scope="row">{s.label}</th>
                      <td>{t}</td>
                      <td>{q ? pct(q[t], 0) : ""}%</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </>
        )}
      </div>
    </div>
  );
}

export default function Playground({ budget, strategy }: { budget: number; strategy: StrategyId }) {
  const [mode, setMode] = useState<Mode>("draw");
  const ids = MODES.map((m) => m.id);
  const { refs, onKey } = useRovingTabs(ids, mode, setMode);
  return (
    <div className="card">
      <div role="tablist" aria-label="Playground mode" className="tabs">
        {MODES.map((m, i) => (
          <button
            key={m.id}
            ref={(el) => { refs.current[m.id] = el; }}
            role="tab"
            id={`mode-${m.id}`}
            aria-selected={mode === m.id}
            aria-controls="mode-panel"
            tabIndex={mode === m.id ? 0 : -1}
            className={`tab ${mode === m.id ? "on" : ""}`}
            onClick={() => setMode(m.id)}
            onKeyDown={(e) => onKey(e, i)}
          >
            {m.name}
          </button>
        ))}
      </div>
      <div role="tabpanel" id="mode-panel" aria-labelledby={`mode-${mode}`} className="panel">
        {mode === "look" && <Look budget={budget} strategy={strategy} />}
        {mode === "guess" && <Guess budget={budget} strategy={strategy} />}
        {mode === "draw" && <Draw budget={budget} strategy={strategy} />}
      </div>
    </div>
  );
}

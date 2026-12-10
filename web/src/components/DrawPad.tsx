"use client";
import { useEffect, useRef } from "react";

/** White-on-black drawing surface. Calls onChange with the canvas after strokes (debounced) and null when cleared. */
export default function DrawPad({ onChange }: { onChange: (c: HTMLCanvasElement | null) => void }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const drawing = useRef(false);
  const last = useRef<[number, number] | null>(null);
  const timer = useRef<number | undefined>(undefined);

  const clear = () => {
    const c = ref.current!;
    const ctx = c.getContext("2d")!;
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, c.width, c.height);
  };
  useEffect(clear, []);

  const pos = (e: React.PointerEvent): [number, number] => {
    const c = ref.current!, r = c.getBoundingClientRect();
    return [((e.clientX - r.left) / r.width) * c.width, ((e.clientY - r.top) / r.height) * c.height];
  };
  const notify = () => {
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => onChange(ref.current), 60);
  };
  const stroke = (to: [number, number]) => {
    const ctx = ref.current!.getContext("2d")!;
    ctx.strokeStyle = "#fff";
    ctx.fillStyle = "#fff";
    ctx.lineWidth = 22;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    const from = last.current ?? to;
    ctx.beginPath();
    ctx.moveTo(from[0], from[1]);
    ctx.lineTo(to[0], to[1]);
    ctx.stroke();
    last.current = to;
  };

  return (
    <div className="drawpad">
      <canvas
        ref={ref}
        width={280}
        height={280}
        role="img"
        aria-label="Drawing area. Draw a digit with a mouse, pen or finger."
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          drawing.current = true;
          last.current = null;
          stroke(pos(e));
          notify();
        }}
        onPointerMove={(e) => {
          if (!drawing.current) return;
          stroke(pos(e));
          notify();
        }}
        onPointerUp={() => {
          drawing.current = false;
          last.current = null;
          notify();
        }}
        onPointerCancel={() => {
          drawing.current = false;
          last.current = null;
        }}
      />
      <button
        type="button"
        className="btn"
        onClick={() => {
          clear();
          onChange(null);
        }}
      >
        Clear
      </button>
    </div>
  );
}

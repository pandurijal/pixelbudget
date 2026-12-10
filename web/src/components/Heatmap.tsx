"use client";
import { useEffect, useRef } from "react";

/** Keep-frequency (0..1 per pixel) drawn on a 28x28 canvas, dark = never kept, bright = always kept. */
export default function Heatmap({ freq, label }: { freq: number[]; label: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const ctx = c.getContext("2d")!;
    const img = ctx.createImageData(28, 28);
    for (let i = 0; i < 784; i++) {
      const t = Math.min(1, Math.max(0, freq[i]));
      // dark navy -> orange -> pale yellow
      const r = Math.round(20 + 235 * Math.min(1, t * 1.6));
      const g = Math.round(22 + 200 * Math.max(0, t * 1.3 - 0.3));
      const b = Math.round(40 + 120 * Math.max(0, t - 0.7) * 3 - 30 * t);
      img.data[4 * i] = r;
      img.data[4 * i + 1] = g;
      img.data[4 * i + 2] = Math.max(0, Math.min(255, b));
      img.data[4 * i + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [freq]);
  return <canvas ref={ref} width={28} height={28} role="img" aria-label={label} className="pix" />;
}

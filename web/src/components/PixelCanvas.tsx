"use client";
import { useEffect, useRef } from "react";

type Props = {
  pixels: ArrayLike<number>; // 784 values, 0-255
  kept?: Set<number> | null; // if given, only these pixels are shown
  label: string; // alt text
  className?: string;
};

/** 28x28 image drawn on a canvas. Dropped pixels are dark slate; kept pixels that are blank are faint blue. */
export default function PixelCanvas({ pixels, kept, label, className }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const ctx = c.getContext("2d")!;
    const img = ctx.createImageData(28, 28);
    for (let i = 0; i < 784; i++) {
      const isKept = !kept || kept.has(i);
      const v = pixels[i];
      let rgb: [number, number, number];
      if (!isKept) rgb = [24, 26, 33];
      else if (kept && v < 8) rgb = [44, 78, 124];
      else rgb = [v, v, v];
      if (kept && isKept && v >= 8) rgb = [Math.max(v, 60), Math.max(v, 60), Math.max(v, 60)];
      img.data[4 * i] = rgb[0];
      img.data[4 * i + 1] = rgb[1];
      img.data[4 * i + 2] = rgb[2];
      img.data[4 * i + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [pixels, kept]);
  return <canvas ref={ref} width={28} height={28} role="img" aria-label={label} className={`pix ${className ?? ""}`} />;
}

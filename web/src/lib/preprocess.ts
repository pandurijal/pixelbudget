/** Turn a drawing (white strokes on black) into a 28x28 image the way MNIST digits look:
 *  the drawing is scaled to fit a 20x20 box, then moved so its centre of mass is at the middle. */
export function canvasToMnist(src: HTMLCanvasElement): Float32Array | null {
  const w = src.width, h = src.height;
  const d = src.getContext("2d")!.getImageData(0, 0, w, h).data;
  let x0 = w, y0 = h, x1 = -1, y1 = -1;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      if (d[4 * (y * w + x)] > 24) {
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
  if (x1 < 0) return null;
  const bw = x1 - x0 + 1, bh = y1 - y0 + 1;
  const scale = 20 / Math.max(bw, bh);
  const tw = Math.max(1, Math.round(bw * scale)), th = Math.max(1, Math.round(bh * scale));

  const small = document.createElement("canvas");
  small.width = small.height = 28;
  const sc = small.getContext("2d")!;
  sc.fillStyle = "#000";
  sc.fillRect(0, 0, 28, 28);
  sc.imageSmoothingQuality = "high";
  sc.drawImage(src, x0, y0, bw, bh, Math.round((28 - tw) / 2), Math.round((28 - th) / 2), tw, th);

  const px = sc.getImageData(0, 0, 28, 28).data;
  let m = 0, cx = 0, cy = 0;
  for (let y = 0; y < 28; y++)
    for (let x = 0; x < 28; x++) {
      const v = px[4 * (y * 28 + x)];
      m += v; cx += v * x; cy += v * y;
    }
  const dx = Math.round(13.5 - cx / m), dy = Math.round(13.5 - cy / m);

  const out = document.createElement("canvas");
  out.width = out.height = 28;
  const oc = out.getContext("2d")!;
  oc.fillStyle = "#000";
  oc.fillRect(0, 0, 28, 28);
  oc.drawImage(small, dx, dy);
  const o = oc.getImageData(0, 0, 28, 28).data;
  const res = new Float32Array(784);
  for (let i = 0; i < 784; i++) res[i] = o[4 * i] / 255;
  return res;
}

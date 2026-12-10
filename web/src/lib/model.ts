// In-browser inference with onnxruntime-web (wasm backend). Models and wasm files are
// served from this site (see scripts/prepare-assets.mjs); nothing is fetched from elsewhere.
import type { InferenceSession } from "onnxruntime-web/wasm";
import type { StrategyId } from "./data";

const BASE = process.env.NEXT_PUBLIC_BASE_PATH ?? "";
type Ort = typeof import("onnxruntime-web/wasm");

let ortPromise: Promise<Ort> | null = null;
function loadOrt(): Promise<Ort> {
  ortPromise ??= import("onnxruntime-web/wasm").then((ort) => {
    ort.env.wasm.wasmPaths = `${BASE}/ort/`;
    ort.env.wasm.numThreads = 1; // no SharedArrayBuffer, so no special headers are needed
    ort.env.wasm.proxy = false;
    return ort;
  });
  return ortPromise;
}

const sessions = new Map<string, Promise<InferenceSession>>();
function session(strategy: StrategyId, budget: number): Promise<InferenceSession> {
  const key = `${strategy}_${budget}`;
  let s = sessions.get(key);
  if (!s) {
    s = loadOrt().then((ort) => ort.InferenceSession.create(`${BASE}/models/${key}.onnx`, { executionProviders: ["wasm"] }));
    sessions.set(key, s);
  }
  return s;
}

function softmax(z: ArrayLike<number>): number[] {
  const m = Math.max(...Array.from(z));
  const e = Array.from(z, (v) => Math.exp(v - m));
  const t = e.reduce((a, c) => a + c, 0);
  return e.map((v) => v / t);
}

/** Class probabilities for one 28x28 image with values in [0, 1]. The model applies its mask itself. */
export async function predictProbs(strategy: StrategyId, budget: number, pixels: Float32Array): Promise<number[]> {
  const [ort, sess] = await Promise.all([loadOrt(), session(strategy, budget)]);
  const out = await sess.run({ pixels: new ort.Tensor("float32", pixels, [1, 784]) });
  return softmax(out.logits.data as Float32Array);
}

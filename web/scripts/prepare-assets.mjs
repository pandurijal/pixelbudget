// Copies the exported ONNX models and the onnxruntime-web wasm files into public/,
// so the built page loads everything from its own origin (no CDN).
import { cpSync, mkdirSync, readdirSync, existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const models = path.resolve(root, "../research/results/onnx");
const ort = path.resolve(root, "node_modules/onnxruntime-web/dist");

mkdirSync(path.join(root, "public/models"), { recursive: true });
mkdirSync(path.join(root, "public/ort"), { recursive: true });
if (!existsSync(models)) throw new Error(`missing ${models}; run the research export first`);
for (const f of readdirSync(models).filter((f) => f.endsWith(".onnx"))) cpSync(path.join(models, f), path.join(root, "public/models", f));
for (const f of ["ort-wasm-simd-threaded.wasm", "ort-wasm-simd-threaded.mjs"]) cpSync(path.join(ort, f), path.join(root, "public/ort", f));
const noise = path.resolve(root, "../research/results/noise");
mkdirSync(path.join(root, "public/noise"), { recursive: true });
for (const f of ["accuracy_vs_budget.png", "accuracy_vs_sigma.png", "masks_clean_vs_noise.png"]) cpSync(path.join(noise, f), path.join(root, "public/noise", f));
console.log("assets copied");

# pixelbudget

This is a small educational re-implementation of an existing idea (jointly learning a sensor sampling mask and a classifier). It is not a new method. I built it to understand the idea and to explain it clearly.

**Question:** if a sensor may keep only a fixed share of an image's pixels, which pixels should it keep? And does the answer still hold when the kept pixels are noisy?

**Setup:** MNIST, a small MLP (784-64-10), a dropped pixel is set to 0. Six ways to choose the pixels: random, uniform grid, highest variance, highest ANOVA F-score, L1 logistic regression, and a mask learned together with the classifier.

## Results without noise

Test accuracy (%), mean ± standard deviation over 20 seeds, same training settings for every strategy.

| Pixels kept | Random | Uniform | Variance | ANOVA | L1 | Learned |
| --- | --- | --- | --- | --- | --- | --- |
| 1% (8) | 33.9 ± 5.3 | 27.4 ± 0.3 | 52.9 ± 0.2 | 55.1 ± 0.2 | 52.3 ± 0.4 | **60.0 ± 2.4** |
| 2% (16) | 49.0 ± 7.0 | 46.2 ± 0.2 | 64.1 ± 0.3 | 67.3 ± 0.2 | 68.4 ± 0.4 | **80.7 ± 1.5** |
| 5% (39) | 73.2 ± 4.8 | 78.9 ± 0.3 | 82.7 ± 0.3 | 79.1 ± 0.2 | 87.4 ± 0.2 | **92.1 ± 0.3** |
| 10% (78) | 85.8 ± 1.9 | 88.7 ± 0.2 | 89.7 ± 0.3 | 86.8 ± 0.2 | 92.8 ± 0.1 | **95.0 ± 0.2** |
| 25% (196) | 94.1 ± 0.7 | 95.6 ± 0.2 | 95.6 ± 0.2 | 95.3 ± 0.2 | 96.3 ± 0.1 | **96.5 ± 0.1** |

With all 784 pixels the accuracy is 97.1.

With learning rate and epochs tuned per method, the gap at 2% is 81.9% vs 72.3% (learned vs L1, the best baseline; see [research/README.md](research/README.md)).

## Results with noise

Additive Gaussian noise (σ = 0, 0.1, 0.3, 0.5; pixels in [0, 1]; no clipping) on the kept pixels, 10 seeds. Top row: trained clean, tested with noise. Bottom row: mask chosen and classifier trained with the same noise as the test.

![Test accuracy against pixel budget at four noise levels, trained clean (top) and trained with noise (bottom)](research/results/noise/accuracy_vs_budget.png)

## What the data support and do not support

1. Without noise, the learned mask is above every baseline at every budget, by a wide margin at 2% but only about 0.2 points at 25%.
2. Trained clean and tested with noise, that lead does not hold at larger budgets: at σ = 0.3 and 0.5 the learned mask falls behind L1 or variance, by up to 9.5 points.
3. Trained with noise, the learned strategy is ahead of the best baseline from 2% to 25%, but not at 1% with σ = 0.3 or 0.5.
4. Much of this comes from training the classifier with noise, not from learning the mask with noise: at 1% and 2% with σ ≥ 0.3, the clean mask is better than the noise-trained one.
5. The data do not show that learned masks are robust to noise in general, or anything about other images, other noise models or real sensors.

**Limits:** MNIST is a toy dataset; only additive Gaussian noise is simulated (no optics or sensor model); hyperparameters were not retuned for noise; the noise experiment was designed after the noise-free test results had been seen, so the test set is not a fresh one.

Full tables, statistics, checks and related work: [`research/README.md`](research/README.md).

## Reproduce

Run from the repository root. `--download` fetches MNIST once.

```bash
cd research
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m pixelbudget.run tune --download        # choose penalty and temperature on validation data
.venv/bin/python -m pixelbudget.run grid --final --export-onnx
.venv/bin/python -m pixelbudget.noise                      # about 24 min per seed on an Apple M3; finished seeds are skipped
.venv/bin/python -m pixelbudget.noise_report
```

The results are already committed, so the noise run skips seeds that exist in `research/results/noise/`; delete the `seed_*` and `masks_seed_*` files there to recompute them. The other experiments (label-shuffle control, per-strategy training settings) are listed in [`research/README.md`](research/README.md#how-to-run).

## Layout

| Folder | Content |
| --- | --- |
| `research/` | Python 3.12 + PyTorch experiment on MNIST, tests and results |
| `web/` | Next.js (App Router, TypeScript) static explainer page, reads only precomputed JSON from `research/results/` |

Citations, with what was and was not checked for each, are in [`CITATIONS.md`](CITATIONS.md).

## Run the web page locally

```bash
cd research && .venv/bin/python -m pixelbudget.web_data   # optional: refresh web/src/data from research/results
cd ../web && npm install
npm run dev                                                # http://localhost:3000
# static export, same files that would be hosted:
npm run build && npm run serve                             # serves web/out on http://localhost:3000
```

The Draw tab runs the exported ONNX models in the browser with onnxruntime-web (wasm, single thread). `npm run dev` and `npm run build` first copy the models from `research/results/onnx/` and the runtime's wasm file (about 15 MB, loaded only when the Draw tab is used) into `web/public/`, so everything is served from the page's own origin. Set `NEXT_PUBLIC_BASE_PATH` (for example `/pixelbudget`) if the page is hosted in a sub-folder.

Set `NEXT_PUBLIC_REPO_URL` at build time to show the repository link in the footer. The built page makes no requests to other sites, sets no cookies and has no analytics.

License: MIT.

# pixelbudget

This is a small educational re-implementation of an existing idea (jointly learning a sensor sampling mask and a classifier). It is not a new method. I built it to understand the idea and to explain it clearly.

**Question:** if a sensor may keep only a fixed share of an image's pixels, which pixels should it keep?

A second question: does this still hold when the kept pixels are noisy? In short, only partly: see the [noise experiment](research/README.md#noise-experiment).

## Layout

| Folder | Content |
| --- | --- |
| `research/` | Python 3.12 + PyTorch experiment on MNIST, tests, results, and its own README with the full details |
| `web/` | Next.js (App Router, TypeScript) static explainer page. It reads only precomputed JSON copied from `research/results/` |

See [`research/README.md`](research/README.md) for how to run it, the related work, and the limits. Citations are in [`CITATIONS.md`](CITATIONS.md); every entry is marked "verify before publishing".

License: MIT.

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

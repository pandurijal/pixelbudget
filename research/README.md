# pixelbudget / research

This is a small educational re-implementation of an existing idea (jointly learning a sensor sampling mask and a classifier). It is not a new method. I built it to understand the idea and to explain it clearly.

## The question

A sensor may keep only a fixed share of the pixels of an image (the *budget*). Which pixels should it keep so that a classifier can still read the digit? Six strategies are compared with the same budget and the same training length for the final classifier:

1. **Random:** exactly k pixels chosen at random (redrawn per seed).
2. **Uniform:** about k pixels on a regular grid (see `pixelbudget/masks.py` for how budgets that do not divide evenly are handled).
3. **Variance:** the k pixels with the highest variance across the training images (computed on the training set only).
4. **ANOVA:** the k pixels with the highest univariate one-way ANOVA F-score against the training labels (training set only; a pixel with zero within-class variance gets score 0).
5. **L1:** the k pixels with the largest total absolute weight of an L1-regularised multinomial logistic regression trained on the training set only (written from scratch, see `pixelbudget/l1.py`). A regularisation path is followed from strong to weak L1 penalty and stopped at the first penalty with at least k pixels that have a non-zero weight; the top k by total absolute weight are kept (if the path ends before that, the top k at the end of the path). Pixels are not standardised, and the path settings are not tuned.
6. **Learned:** one trainable score per pixel.
   - *Stage A:* train a classifier together with a soft mask `sigmoid(score / T)`, with `T` lowered during training, plus a penalty that pushes the total mask value toward the budget k.
   - *Stage B:* keep the top-k pixels by score as a hard mask and train a fresh classifier on it for the same number of epochs as the baselines. Only the Stage B classifier is evaluated.

Setup: MNIST, 55,000 train / 5,000 validation (fixed seed) / 10,000 test (untouched until the final evaluation), an MLP with 784 inputs, 64 hidden units and 10 outputs, a masked pixel set to 0. Budgets 1, 2, 5, 10, 25 and 100 percent (100 is a sanity check), 20 seeds (v1: 5), mean, standard deviation and median reported. The masks of `uniform`, `variance`, `anova` and `l1` do not depend on the seed (only the classifier initialisation and batch order do); the masks of `random` and `learned` do. The penalty weight and the final temperature of the learned strategy are chosen on the validation set only. The baselines are not tuned beyond the shared settings in `config.yaml`, except in the separate per-strategy table below.

## How to run

```bash
cd research
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest -q                       # no network needed

.venv/bin/python -m pixelbudget.run tune --download # validation only (--download fetches MNIST once)
.venv/bin/python -m pixelbudget.run grid            # validation accuracy only
.venv/bin/python -m pixelbudget.run grid --final --export-onnx   # test accuracy
.venv/bin/python -m pixelbudget.run shuffle2                  # label-shuffle control, real validation labels (50 seeds)
.venv/bin/python -m pixelbudget.run shuffle2 --shuffle-val      # same, validation labels shuffled too
.venv/bin/python -m pixelbudget.run analyze-shuffle --compare-v1 results/v1b/shuffle_control.json
.venv/bin/python -m pixelbudget.run tune-training               # per-strategy lr and epochs, validation only
.venv/bin/python -m pixelbudget.run grid --final --out results/per_strategy --training-tuning results/training_tuning.json
.venv/bin/python -m pixelbudget.run analyze --compare-v1 results/v1b
.venv/bin/python -m pixelbudget.noise                # noise experiment, about 24 min per seed on an Apple M3; finished seeds are skipped
.venv/bin/python -m pixelbudget.noise_report         # results/noise/: tables, statistics, figures
```

All settings are in `config.yaml`. Outputs go to `results/`: `results.csv`, `results.json`, `accuracy_vs_budget.png`, `learned_masks.png`, `selection_frequency.png`, `masked_examples.png`, `analysis.json`, `shuffle_control_*.json`, `shuffle_analysis.json`, `shuffle_control.png`, `training_tuning.json`, `per_strategy/`, `examples.json` (20 fixed test digits), `masks.npz`, and optionally `onnx/`. Earlier runs are kept: `results/v1/` (first run, 5 seeds) and `results/v1b/` (20 seeds, five strategies, first label-shuffle control and the sensitivity study).

## Main plot

![Test accuracy against pixel budget for six pixel-selection strategies](results/accuracy_vs_budget.png)

Test accuracy (%), mean ± standard deviation over 20 seeds, shared settings (MLP 784-64-10, lr 0.001, 15 epochs for every strategy). The seed-independent masks (uniform, variance, ANOVA, L1) vary only through classifier initialisation and batch order, hence their small standard deviations.

| Budget | Random | Uniform | Variance | ANOVA | L1 | Learned |
| --- | --- | --- | --- | --- | --- | --- |
| 1% (8 px) | 33.9 ± 5.3 | 27.4 ± 0.3 | 52.9 ± 0.2 | 55.1 ± 0.2 | 52.3 ± 0.4 | **60.0 ± 2.4** |
| 2% (16 px) | 49.0 ± 7.0 | 46.2 ± 0.2 | 64.1 ± 0.3 | 67.3 ± 0.2 | 68.4 ± 0.4 | **80.7 ± 1.5** |
| 5% (39 px) | 73.2 ± 4.8 | 78.9 ± 0.3 | 82.7 ± 0.3 | 79.1 ± 0.2 | 87.4 ± 0.2 | **92.1 ± 0.3** |
| 10% (78 px) | 85.8 ± 1.9 | 88.7 ± 0.2 | 89.7 ± 0.3 | 86.8 ± 0.2 | 92.8 ± 0.1 | **95.0 ± 0.2** |
| 25% (196 px) | 94.1 ± 0.7 | 95.6 ± 0.2 | 95.6 ± 0.2 | 95.3 ± 0.2 | 96.3 ± 0.1 | **96.5 ± 0.1** |
| 100% | 97.1 ± 0.1 | 97.1 ± 0.1 | 97.1 ± 0.1 | 97.1 ± 0.1 | 97.1 ± 0.1 | 97.1 ± 0.1 |

**Learned versus random, paired by seed** (20 seeds; bootstrap 95% CI of the mean paired difference, 10,000 resamples; the pairing is loose because the random mask also changes with the seed):

| Budget | Mean difference (points) | 95% CI | Seeds where learned wins |
| --- | --- | --- | --- |
| 1% | 26.0 | [23.5, 28.5] | 20 / 20 |
| 2% | 31.8 | [28.7, 34.9] | 20 / 20 |
| 5% | 18.9 | [16.8, 21.0] | 20 / 20 |
| 10% | 9.2 | [8.3, 10.1] | 20 / 20 |
| 25% | 2.5 | [2.2, 2.8] | 20 / 20 |

**Learned versus the best non-learned baseline** (shared settings): +4.9 points at 1% (ANOVA), +12.3 at 2% (L1), +4.7 at 5% (L1), +2.2 at 10% (L1), +0.2 at 25% (L1). The L1 baseline is the strongest non-learned strategy from 2% upward, and the gap at 25% is within what two seed-to-seed standard deviations cover.

**Per-strategy training settings** (an additional table, not a replacement). For every strategy I picked the learning rate ∈ {0.0003, 0.001, 0.003} and epochs ∈ {15, 30} on the validation set at 5% budget (2 seeds), then re-ran the grid with that setting (`results/per_strategy/`; test accuracy, 20 seeds; 100% is skipped because the strategies no longer share a setting). The penalty and final temperature of the learned strategy were not changed. Every strategy picked the largest values in the grid (lr 0.003, 30 epochs), so this is effectively one new common setting, and a larger lr or longer training might help further; I did not explore beyond the grid.

| Budget | Random | Uniform | Variance | ANOVA | L1 | Learned |
| --- | --- | --- | --- | --- | --- | --- |
| 1% | 35.2 ± 5.6 | 28.5 ± 0.2 | 56.0 ± 0.3 | 57.5 ± 0.3 | 55.3 ± 0.3 | **63.5 ± 3.2** |
| 2% | 51.4 ± 7.7 | 48.9 ± 0.2 | 68.1 ± 0.3 | 70.9 ± 0.3 | 72.3 ± 0.3 | **81.9 ± 1.6** |
| 5% | 77.1 ± 4.7 | 83.1 ± 0.3 | 86.8 ± 0.2 | 83.0 ± 0.3 | 91.4 ± 0.3 | **94.6 ± 0.2** |
| 10% | 89.1 ± 1.7 | 91.5 ± 0.2 | 92.0 ± 0.2 | 89.5 ± 0.3 | 95.0 ± 0.2 | **96.6 ± 0.1** |
| 25% | 95.7 ± 0.5 | 97.0 ± 0.2 | 96.3 ± 0.1 | 96.3 ± 0.2 | 96.9 ± 0.2 | **97.2 ± 0.1** |

Learned stays first everywhere. Its lead over the best baseline is +6.0 at 1% (ANOVA), +9.6 at 2% (L1), +3.2 at 5% (L1), +1.6 at 10% (L1) and +0.2 at 25% (uniform). Training longer helps all strategies, and mostly the weaker ones.

## Noise experiment

**Question:** does the choice of pixels still help when the recorded pixels are noisy, and should the mask be learned with noise?

Gaussian noise with σ ∈ {0, 0.1, 0.3, 0.5} (pixels in [0, 1]) is added to the kept pixels only, without clipping. 10 seeds, all budgets, all six strategies.

- **(a)** Masks and classifier trained clean, tested with noise. The masks are the ones in `results/masks.npz`.
- **(b)** Mask chosen and classifier trained at the same σ as the test. Learned uses noise in both stages; variance, ANOVA and L1 rank pixels on one noisy draw of the training set; random and uniform use no data, so only their classifier changes.
- **Clean mask + noisy training:** the clean learned mask with a classifier trained with noise, to separate the effect of the mask from that of the classifier.

Test noise is the same for every strategy at a given seed and σ; training noise is redrawn for every minibatch. No hyperparameter was retuned for noise. At σ = 0 all 310 test accuracies equal those of the noise-free run exactly.

![Accuracy against pixel budget, per noise level](results/noise/accuracy_vs_budget.png)

![Accuracy against noise level, per budget](results/noise/accuracy_vs_sigma.png)

Full tables (mean ± standard deviation): [`results/noise/tables.md`](results/noise/tables.md). Per-seed values: `results/noise/seed_*.csv`.

**Learned minus the best non-learned baseline** (accuracy points, paired by seed; the baseline, in brackets, is the one with the highest mean test accuracy in that cell; ≈ marks a bootstrap 95% CI that includes 0):

| Setting | 1% | 2% | 5% | 10% | 25% |
| --- | --- | --- | --- | --- | --- |
| no noise | +4.7 (ANOVA) | +12.3 (L1) | +4.6 (L1) | +2.3 (L1) | +0.2 (L1) |
| (a) σ=0.1 | +3.9 (ANOVA) | +13.1 (L1) | +4.4 (L1) | +2.1 (L1) | +0.0 (L1) ≈ |
| (a) σ=0.3 | +3.1 (ANOVA) | +10.2 (variance) | +1.1 (L1) | -1.7 (L1) | -3.0 (variance) |
| (a) σ=0.5 | +1.9 (ANOVA) | +7.0 (variance) | -1.7 (L1) | -5.3 (L1) | -9.5 (variance) |
| (b) σ=0.1 | +3.9 (ANOVA) | +12.2 (L1) | +5.0 (L1) | +2.4 (L1) | +0.3 (L1) |
| (b) σ=0.3 | -1.2 (ANOVA) ≈ | +7.8 (ANOVA) | +7.3 (L1) | +2.8 (L1) | +0.2 (L1) |
| (b) σ=0.5 | -1.6 (ANOVA) | +3.3 (ANOVA) | +5.1 (variance) | +3.4 (L1) | +0.3 (variance) |

**Noise-trained mask minus clean mask, both with a noise-trained classifier:**

| Setting | 1% | 2% | 5% | 10% | 25% |
| --- | --- | --- | --- | --- | --- |
| (b) σ=0.1 | -0.1 ≈ | -0.6 ≈ | +0.3 | +0.1 ≈ | +0.1 ≈ |
| (b) σ=0.3 | -4.7 | -1.6 | +0.0 ≈ | +0.5 | +0.3 |
| (b) σ=0.5 | -4.3 | -1.0 | +1.2 | +1.7 | +0.7 |

![Learned masks, trained clean and with noise](results/noise/masks_clean_vs_noise.png)

**What the data support and do not support**

1. Without noise, the learned mask is above every baseline at every budget, by 12.3 points at 2% but only 0.2 at 25%.
2. Trained clean and tested with noise, that lead does not hold at larger budgets: the learned mask falls behind L1 or variance at σ = 0.3 (10% and 25%) and σ = 0.5 (5% to 25%), by up to 9.5 points.
3. Trained with noise, the learned strategy is ahead of the best baseline at 2% to 25% (by 0.2 to 12.2 points), but not at 1% with σ = 0.3 or 0.5.
4. Much of this comes from training the classifier with noise: the clean mask with a noisy classifier is better than the noise-trained mask at 1% and 2% for σ ≥ 0.3 (by up to 4.7 points), and at 5% and above the noise-trained mask adds at most 1.7 points.
5. The data do not show that learned masks are robust to noise in general, that learning the mask with noise is always better, or anything about other images, other noise (photon, read-out with clipping) or real sensors.

**Observations without a tested explanation.** With more noise, noise-trained masks keep more neighbouring pixels (at 5%, the share of kept pixels with a kept neighbour goes from 1% when clean to 35% at σ = 0.5; at 10%, from 18% to 67%). Averaging noise over neighbours could explain this, and why compact masks (variance, L1) hold up better in (a). The weaker noise-trained mask at 1% and 2% may be due to the penalty and temperature, which were tuned without noise.

## Related work

See [`../CITATIONS.md`](../CITATIONS.md) for what was checked for each entry and what is still open.

- **LOUPE** (Bahadir, Wang, Dalca, Sabuncu; IEEE Transactions on Computational Imaging, 2020; an earlier version appeared at IPMI 2019). Learns a sampling pattern in MRI k-space jointly with a reconstruction model under a sparsity constraint. This project is a much smaller, different setting: selecting pixels in ordinary images for classification. Its relaxation (a sigmoid probability map, a stochastic sigmoid, and a normalization layer that enforces the budget) differs from mine; my penalty-based Stage A is closer to the regularizer used in the earlier version.
- **Bezzam et al.** (arXiv 2211.12864; the title on the arXiv listing is "Privacy-Enhancing Optical Embeddings for Lensless Classification"). Jointly optimizes an optical mask and a classifier end to end.
- **SACoD** (Fu et al., ICCV 2021). Co-designs a coded sensor mask and a CNN for a lensless camera.
- **Lu et al.** (arXiv 2307.15184, "An approach to Physics Based Single Photon Vision System Design"). Studies a single-pixel camera with a learned sensing matrix under a photon-noise model.
- **Background:** Chakrabarti 2016 (learning sensor multiplexing by back-propagation), Jang et al. 2017 (Gumbel-softmax), Maddison et al. 2017 (the concrete distribution), and MNIST (LeCun et al.).

**Where this project differs:** a toy dataset (MNIST), a pixel-count budget only, no optics, only additive Gaussian noise (no sensor noise model), no reconstruction. All code was written from scratch for this project; no code from the related repositories was used.

## Checks and diagnostics

**Protocol and test-set use.** The learned method and its hyperparameters (penalty 1.0, final temperature 0.05, lr 0.001, 15 epochs in the shared setting) were fixed in the first run (`results/v1/`) and were not changed afterwards. The test set was read several times: the first run (v1), the extended 20-seed run, the first label-shuffle control and the sensitivity study (both in `results/v1b/`), and in this round the 20-seed run with L1, the two 50-seed label-shuffle controls and the per-strategy grid. No method choice was made from test results. The noise experiment was designed after the test results above had been seen and reports test accuracy again, so this test set is not a fresh one. The only choices made from data are the learned penalty and temperature (validation, real labels, v1) and the per-strategy lr and epochs (validation, 5% budget).

**Reproducibility.** In the extended run the full grid was run twice with the same seeds: all 600 validation accuracies and all 600 masks were identical (same machine and library versions; the second run was validation-only). In this round the shared-setting grid again reproduced all 600 earlier test accuracies exactly.

**Sanity checks.** All hard masks keep exactly k pixels; at 100% every strategy equals the unmasked baseline (difference 0 by construction, so this checks the plumbing only); no training or validation image is byte-identical to a test image.

### Label-shuffle control (50 seeds)

Training labels are shuffled (seed-dependent permutation), test labels stay real. Epochs (15) and hyperparameters are fixed, there is no checkpoint selection, and the validation labels are never read by training or by the mask computation (they are only used to report a validation accuracy). The ANOVA ranking is computed with the shuffled labels. I ran it twice: with real validation labels, and with the validation labels shuffled by an independent permutation. The majority-class predictor (always predict digit 1, the most frequent training label) scores **11.35%** on the test set.

| Strategy | Budget | Mean | Median | Min | Max | Runs > 12.35% |
| --- | --- | --- | --- | --- | --- | --- |
| learned | 1% | 11.6 | 11.5 | 4.3 | 16.8 | 10 / 50 |
| random | 1% | 12.1 | 11.7 | 10.8 | 16.4 | 15 / 50 |
| ANOVA | 1% | 12.0 | 11.6 | 5.8 | 19.5 | 13 / 50 |
| learned | 10% | 12.1 | 11.6 | 8.5 | 16.6 | 19 / 50 |
| random | 10% | 12.0 | 12.2 | 7.4 | 15.7 | 23 / 50 |
| ANOVA | 10% | 12.1 | 12.0 | 7.1 | 16.8 | 23 / 50 |

- **Shuffling the validation labels changed nothing.** All 300 test accuracies are bit-identical between the two controls, and seeds 0 to 9 of the learned strategy are identical to the earlier 10-seed control. This is expected, since nothing in the pipeline reads the validation labels. So the explanation "selection on real validation labels causes the excess" is **not supported** by this control. I removed that possibility by construction and the excess is still there.
- **The excess is not specific to the learned mask.** Random masks, which use no labels at all, show the same mean (about 12%) and the same spread as the learned and ANOVA masks.
- **Where it comes from (observation from the per-class numbers).** At 1% budget the classifier predicts digit 1 for 88 to 92% of the test images, so accuracy sits near the 11.35% share of that digit (digit 1 is recognised 94 to 97% of the time; every other digit 0 to 6%). At 10% budget predictions are more spread out, but digit 1 is still predicted for 30 to 38% of the images and is correct 42 to 49% of the time, while the other nine digits are each correct only 2 to 14% of the time (the nine together contribute 6.5 to 7.3 points, less than the 8.9 they would contribute at 10% each). Digit 1 contributes 4.8 to 5.6 points. So the average of about 12% (above 10%) comes mostly from digit 1 being both the most frequent training label and a compact, easy-to-recognise cluster of images that the classifier tends to label "1", at the cost of the other digits. That is consistent with similar digits receiving the same label, but it is systematic rather than luck. Within single runs the accuracy minus the accuracy expected if predictions were independent of the true class is on average +0.4 to +1.7 points (see `shuffle_analysis.json`).
- **Spread.** A single run can reach 16 to 19.5% (maximum 19.5%, ANOVA at 1%) or fall to 4.3%, because with a few kept pixels the classifier maps a few image clusters to labels. I found no sign of a leak, but I did not rule out every explanation, and this is an interpretation of the numbers, not proof. One channel I cannot remove without changing the method: the learned penalty and temperature were chosen earlier with real labels.

### Sensitivity of the learned strategy (from the previous round, `results/v1b/sensitivity.json`)

Penalty ∈ {0.1, 1, 10} × final temperature ∈ {0.5, 0.1, 0.05} × epochs ∈ {15, 30}; 5 seeds per cell; every cell is reported on validation and test.

- At 1%, test accuracy of the learned strategy ranges from 47.4% to 63.3% across the 18 cells. It is much more sensitive to the setup there than at 10%. The best cell on validation at 15 epochs was penalty 0.1 / T 0.05 (60.3% val, 61.0% test); at 30 epochs it was penalty 1 / T 0.05 (62.5% val, 63.3% test).
- At 10%, the range is 93.8% to 95.2% at 15 epochs and 95.6% to 96.3% at 30 epochs.
- Every learned cell is above random and uniform trained for the same number of epochs. A final temperature of 0.5 was usually worse than 0.05; a large penalty (10) was worse at 1%.
### Mask diagnostics (`results/analysis.json`)

- *Constant pixels.* 71 of 784 pixels are zero in every training image. They make up about 9% of the kept pixels of random masks. For uniform it is 0% at 1% and 2%, and 2.6%, 6.4% and 7.7% at 5%, 10% and 25%. Variance, ANOVA, L1 and learned masks keep none.
- *Overlap across seeds.* Learned masks are far more similar to each other than random masks are: mean pairwise Jaccard 0.41, 0.26, 0.30, 0.35 and 0.59 at 1, 2, 5, 10 and 25%, against 0.005, 0.011, 0.026, 0.053 and 0.144 expected for two independent random masks. They share structure, but 19 to 20 of the 20 masks per budget are distinct.
- *Uniform vs random at 1% and 2%.* Uniform is below random on average at 1% (27.4 vs 33.9) and 2% (46.2 vs 49.0), but random has a wide spread (25.5 to 43.4 at 1%; 34.1 to 64.8 at 2%), and uniform is above the random mean from 5% on. At 1%, 18 of 20 random masks beat uniform; at 2%, 14 of 20; at 5% only 1 of 20. Constant pixels do not explain it. The kept pixels of the uniform mask at 1% have a lower mean training variance than random ones (0.044 vs 0.068) and a lower mean ANOVA F-score (649 vs 839): the fixed grid places pixels toward the edges of the image, where digits have little ink. This is a description of the numbers, not a tested explanation.
- *Variance, ANOVA and L1* pick compact regions in the centre, with much higher variance and F-scores than random or uniform pixels (see `selection_frequency.png`). L1 keeps more scattered pixels than variance and is clearly better from 5% up; ANOVA is slightly worse than uniform at 10% (86.8 vs 88.7), possibly because univariate scoring cannot see that neighbouring pixels are redundant (a hypothesis).

## What I learned and limits

**Results.** On this setup the learned mask beat every other strategy at every budget below 100%, in 20 of 20 seeds against random. The non-learned data-driven baselines get a large part of the way: ANOVA, variance and L1 are far above random and uniform at 1% and 2%, and L1 comes within 2 to 5 points of the learned mask from 5% to 10%. At 25% the learned mask is only about 0.2 points above L1 (0.2 above uniform with longer training). So most of the benefit of choosing pixels from data is available without joint training, and the extra gain from learning the mask is clearest at 1% to 5%. The learned masks differ from seed to seed, so there is no single best mask.

**Caveats on these numbers.**
- Only the learned strategy had its penalty and temperature tuned (validation, 5% budget, 2 seeds, v1). The L1 path settings and the other baselines were not tuned. At 1% the learned result depends noticeably on the hyperparameters (47 to 63% in the sensitivity grid).
- The per-strategy training grid is small and all strategies picked its edge, so it does not show what the best setting would be.
- The label-shuffle accuracy is above 10% on average and individual runs reach 16 to 19.5%; the numbers fit a systematic effect of digit 1 (see above), not a leak, but that is an interpretation.
- The reproducibility checks are for one machine and one set of library versions.

**Limits.**
- MNIST is a toy dataset.
- Real sensors have physical limits (noise, pixel size, optics). Only additive Gaussian noise without clipping is simulated.
- In the noise experiment the penalty and temperature of the learned strategy were not retuned, one train/validation split is used, and 10 seeds are run.
- Results depend on hyperparameters and seeds.
- The learned mask is chosen on MNIST digits and may not transfer to other images.
- I only count the number of kept pixels.

# Version 1: PDAL embeddings + nearest-neighbour retrieval as an intensity nowcast

**Question.** Can embeddings trained with the scale-invariant Pairwise Distance Alignment Loss (PDAL), queried by
nearest-neighbour retrieval, estimate a tropical cyclone's current intensity at least as well as plain MSE
regression, especially for Category 4–5 storms?

**Answer on the 2023 validation storms: yes, by a wide margin.** PDAL + kNN has a mean absolute error (MAE) of
6.3 kt, against 9.3 kt for MSE regression on the same backbone and input. It is the only arm whose
major-hurricane bias is near zero. These are validation numbers: checkpoints and k were selected on the same
storms (see Caveats). The 2024–2025 test split was not used.

Run 2026-11-10, branch `feature/v2`, code `tc_analogs.v1`. Outputs are under `data/exports/pdal_v1/` (gitignored),
and the figures are copied to `figures/v1/`.

## Setup

- **Data.**
  - Sample: a window from `StormWindowDataset` with 3 frames of history (t−6 h to t+24 h at 3 h steps).
  - Filters: windows over land at t or t+24 h, or with a non-TS/HU status at the start frame t, are dropped.
  - Model input: the 3-frame stack [t−6 h, t−3 h, t] of 224×224 band 13 brightness temperature, clipped to
    180–320 K and scaled to 0–1. The three channels are normalized with ImageNet mean and std.
  - Label: the best-track intensity at t, interpolated between fixes.
  - Sizes: train (2017–2022) 6,091 windows from 187 storms; validation (2023) 1,431 windows.
- **Evaluation set.** Validation windows whose anchor t is a real 00/06/12/18 UTC best-track fix: 568 windows
  from 31 storms.
- **Arms.**
  - **A (PDAL + kNN).** ResNet-34 (ImageNet weights, fine-tuned), then Linear 512→256, ReLU, Linear 256→256 and
    L2 normalization.
    - Loss: scale-invariant PDAL (paper eqs. 3–4) on the train-standardized intensity.
    - Training: AdamW, learning rate 4×10⁻⁴, batch 128 with at most 4 windows per storm, one random rotation per
      sample (the same angle for all 3 frames), up to 30 epochs. Early stopping (patience 5) on validation kNN
      MAE at k = 10.
    - Prediction: inverse-distance-weighted mean of the k nearest train windows, at most one per storm.
  - **B (MSE regression).** Same backbone and input, head 512→256→1, MSE on the standardized intensity. Early
    stopping on validation MAE.
  - **C (frozen features + kNN).** ImageNet ResNet-34 pooled features, no training, with A's kNN.
  - **D (ResNet-18 ensemble).** The frozen 10-member hurricane-intensity ensemble, run on the single frame at t
    with its own preprocessing. Evaluated only on validation storms it never trained or selected checkpoints on
    (`configs/analog_splits_seen.csv`).
- **Seeds and k.** A and B ran 3 seeds each (mean ± std below). k was tuned in {5, 10, 20, 50} on validation.

## Results

All 568 evaluation windows (31 storms):

| Arm | MAE (kt) | RMSE (kt) | Bias (kt) | Bias at ≥113 kt (n = 36) |
|---|---|---|---|---|
| A: PDAL + kNN | **6.3 ± 0.2** | **8.1 ± 0.4** | +0.0 ± 0.1 | **−1.4 ± 0.9** |
| B: MSE regression | 9.3 ± 1.5 | 12.3 ± 1.4 | +2.2 ± 2.5 | −2.8 ± 5.8 |
| C: frozen ImageNet + kNN | 9.0 | 12.5 | −1.1 | −18.3 |

Storms the ResNet-18 ensemble never saw (478 windows, 28 storms), so that D is comparable. 30 validation storms
are unseen, but 2 of them have no evaluation windows; an earlier version of this report said 30 storms here.

| Arm | MAE (kt) | RMSE (kt) | Bias (kt) | Bias at ≥113 kt (n = 31) |
|---|---|---|---|---|
| A: PDAL + kNN | **6.1 ± 0.1** | **7.9 ± 0.2** | +0.6 ± 0.2 | **−1.2 ± 0.9** |
| B: MSE regression | 9.3 ± 1.8 | 12.4 ± 1.6 | +2.9 ± 2.6 | −2.7 ± 6.0 |
| C: frozen ImageNet + kNN | 8.9 | 12.5 | −0.4 | −18.1 |
| D: ResNet-18 ensemble | 8.6 | 11.3 | −0.8 | −9.8 |

By basin, on the same unseen storms:

| Arm | Atlantic MAE (n = 231) | East Pacific MAE (n = 247) |
|---|---|---|
| A | 5.5 ± 0.3 | 6.7 ± 0.3 |
| B | 9.0 ± 2.0 | 9.7 ± 1.6 |
| C | 7.6 | 10.1 |
| D | 7.5 | 9.7 |

Bias by Saffir–Simpson category of the true intensity at t, all 568 windows (kt):

| Arm | TS (370) | C1 (83) | C2 (43) | C3 (36) | C4 (35) | C5 (1) |
|---|---|---|---|---|---|---|
| A | +1.9 ± 0.1 | −5.7 ± 1.4 | −0.6 ± 0.4 | −3.9 ± 1.1 | −1.4 ± 0.8 | −4.6 ± 3.2 |
| B | +5.4 ± 2.6 | −4.1 ± 2.3 | +0.3 ± 1.8 | −9.5 ± 5.9 | −2.5 ± 5.9 | −13.7 ± 5.9 |
| C | +2.8 | −3.7 | −2.0 | −16.3 | −17.9 | −32.8 |

MAE by category, all 568 windows (kt):

| Arm | TS | C1 | C2 | C3 | C4 | C5 |
|---|---|---|---|---|---|---|
| A | 5.6 ± 0.1 | 9.1 ± 1.2 | 7.1 ± 0.7 | 7.2 ± 0.4 | 4.3 ± 0.4 | 4.6 ± 3.2 |
| B | 8.1 ± 2.2 | 11.3 ± 1.1 | 11.6 ± 2.8 | 16.6 ± 1.5 | 7.9 ± 2.1 | 13.7 ± 5.9 |
| C | 6.4 | 11.6 | 11.0 | 17.9 | 17.9 | 32.8 |

**Embedding geometry.** Spearman correlation between embedding distance and label distance, over all 161,028
pairs of evaluation windows: A 0.767 ± 0.058, C 0.545. A's validation embeddings are close to one-dimensional
(95% of variance on the first principal component), as expected for a 1-D label. See `figures/v1/pca_embeddings.png`.

**Chosen k.** A: 10, 20, 20 (seeds 0–2). C: 10. Validation MAE varied by under 0.3 kt between k = 10 and k = 20.

**Training time.** A 29.4 min and B 11.8 min for 3 seeds each (0.69 h total), on an RTX 5070. Best epochs:
A 19, 16, 22; B 11, 2, 21.

## H2: does retrieval underestimate major hurricanes less than regression?

**Supported on validation, with the small sample stated.** (Revised 2026-11-11: with storm-bootstrap CIs H2 is not established; see "Arm E" below.)
- **Retrieval vs regression.** At ≥113 kt (36 windows from 6 storms, 35 of them Category 4; 20 from Dora,
  EP052023) PDAL + kNN's bias is
  −1.4 ± 0.9 kt, against −2.8 ± 5.8 kt for MSE regression.
- **Across categories.** Category 3 shows the same direction more clearly: −3.9 ± 1.1 against −9.5 ± 5.9 kt.
  The single Category 5 window does too (−4.6 against −13.7 kt).
- **Seed spread.** Regression's ±5.8 kt seed spread at ≥113 kt is larger than the difference between the two
  arms, so at Category 4–5 alone the gap is not resolved. The consistent direction across C3–C5, and A's much
  lower MAE there (4.3 against 7.9 kt in C4), are what support H2.
- **Untrained features.** The frozen-feature arm underestimates majors badly (−18.3 kt), so the advantage comes
  from PDAL training, not from retrieval itself.
- **The existing ensemble.** It underestimates the 31 unseen ≥113 kt windows by −9.8 kt, against −1.2 kt for
  PDAL + kNN.

## Caveats

- **Selection and reporting share the validation split.** Checkpoint selection, k and every number above use the
  2023 storms, so the numbers are optimistic for all trained arms. The final 2024–2025 test run is the check.
- **Small major-hurricane sample.** 36 windows from 6 storms: 2 Atlantic (Franklin AL082023, 5; Lee
  AL132023, 4) and 4 East Pacific, with 20 from Dora (EP052023). Among unseen storms the Atlantic has only Lee's
  4. There is one Category 5 window. H2 rests on these, and Dora dominates them.
- **Regression may be undertrained.** Its validation MAE swung by 4–8 kt between epochs, and with patience 5 one
  seed stopped at epoch 7 (best epoch 2). The shared learning rate (4×10⁻⁴, taken from the PDAL paper) was not
  tuned for MSE, so B's mean and spread partly reflect that. A fairer B would tune its learning rate.
- **Interpolated labels.** Labels between fixes are interpolated. kNN returns neighbours' interpolated labels,
  while evaluation uses fix-anchored windows only.
- **D differs.** The ensemble uses one frame and its own preprocessing, was trained on Atlantic GOES-16 storms
  only, and is evaluated on 2023 storms, including East Pacific GOES-18 storms that are out of its domain.
- **Differences from the paper.** The paper's head (its Fig. 4) has a BatchNorm before the first linear layer;
  this follows the specified Linear–ReLU–Linear–L2 head. The paper min-max scales labels; here they are z-scored.
- **One RAM excursion.** During the A runs or B seed 0, system RAM briefly reached 89.9%, in an evaluation pass
  that the training-loop RAM check did not cover. That check now also covers evaluation passes. No run was
  affected, but its exact timing was not recorded.

## Arm E: the intensity project's recipe on the same data (added 2026-11-11)

**Question.** Is D's gap to PDAL caused by the data it was trained on or by its method? Arm E trains
hurricane-intensity's own recipe on exactly arms A and B's train windows.
- **Recipe.** That is `scripts/train.py` as used for the frozen ensemble:
  - torchvision ResNet-18 with ImageNet weights, fc → 1;
  - the single frame at t, clipped to 180–320 K and scaled to 0–1, repeated to 3 channels, with no ImageNet
    normalization and no augmentation;
  - label kt / 185;
  - Adam, lr 1×10⁻⁴, batch 32, shuffled, fp32;
  - L1 loss;
  - the first strict minimum of validation MAE over a fixed budget.
- **Budget.** It follows the recipe's rule, `epochs_for(6,091 windows, 6,560 steps)`, which gives 34 epochs of
  191 batches.
- **Loss: L1 for E (the recipe's loss; decided 2026-11-12).** The task description said "MSE regression", but the
  recipe and the frozen ensemble use `--loss l1`. E_mse, the same recipe with MSE loss, is a sensitivity check
  reported below the tables, not in them.
- **Input differs slightly from the recipe.** StormWindowDataset resizes the native crop to 224 before clipping,
  while TCDataset clips first; the difference is negligible.
- **Selection set.** Selection used all filtered validation windows, as for A and B.
- **Runs.** 3 seeds each, about 6 min per run (`tc_analogs.v2b.train_e`, outputs in `data/exports/pdal_v2b/E_s*`
  and `E_mse_s*`).

Brackets are 95% storm-bootstrap CIs (1,000 resamples of whole storms). "A − arm" is the paired CI of the MAE
difference, where negative means A is better.

All 568 evaluation windows (31 storms):

| Arm | MAE (kt) | RMSE (kt) | Bias (kt) | Bias at ≥113 kt (n = 36) | A − arm, MAE |
|---|---|---|---|---|---|
| A: PDAL + kNN | **6.3 ± 0.2** [5.5, 7.0] | **8.1 ± 0.4** | +0.0 ± 0.1 | **−1.4 ± 0.9** | – |
| B: MSE regression | 9.3 ± 1.5 [8.2, 10.5] | 12.3 ± 1.4 | +2.2 ± 2.5 | −2.8 ± 5.8 | [−3.95, −2.32] |
| C: frozen ImageNet + kNN | 9.0 [7.6, 10.5] | 12.5 | −1.1 | −18.3 | [−3.81, −1.70] |
| E: hurricane-intensity recipe (L1) | 6.9 ± 0.1 [5.8, 7.9] | 9.0 ± 0.1 | −1.3 ± 0.3 | −5.4 ± 1.1 | [−1.09, −0.17] |

Storms the frozen ensemble never saw (478 windows, 28 storms):

| Arm | MAE (kt) | Bias at ≥113 kt (n = 31) | A − arm, MAE |
|---|---|---|---|
| A | **6.1 ± 0.1** [5.4, 6.8] | **−1.2 ± 0.9** | – |
| B | 9.3 ± 1.8 [8.1, 10.5] | −2.7 ± 6.0 | [−4.11, −2.28] |
| C | 8.9 [7.1, 10.5] | −18.1 | [−3.93, −1.54] |
| D: the frozen ResNet-18 ensemble | 8.6 [7.3, 10.2] | −9.8 | [−3.63, −1.46] |
| E | 6.7 ± 0.1 [5.6, 7.6] | −5.3 ± 1.3 | [−1.04, −0.01] |

**MSE variant, kept out of the tables above.** Arm E uses L1, the recipe's loss (decision of 2026-11-12). The same
recipe with MSE loss (E_mse, 3 seeds) is a sensitivity check only:
- MAE 7.3 ± 0.1 kt [6.3, 8.3] on all 568 windows (RMSE 9.7, bias −0.9, bias at ≥113 kt −6.1; A − E_mse
  [−1.66, −0.47]);
- 7.3 ± 0.1 [6.1, 8.4] on the 478 unseen windows (A − E_mse [−1.81, −0.39]).

Bias by category, all 568 windows (kt): E +0.9 (TS), −6.7 (C1), −2.2 (C2), −6.7 (C3), −5.4 (C4), −6.2 (C5).

- **Mostly data, not method.** Trained on the analog split's Atlantic and East Pacific storms, the recipe drops
  from D's 8.6 kt to 6.7 kt on the same unseen windows. D's gap to PDAL is therefore mostly data and domain:
  - D was trained on Atlantic GOES-16 storms only;
  - more than half of these validation windows are East Pacific.
- **Some of the gap is method.** PDAL + kNN is still 0.6 kt better than E, and the CI excludes zero on all
  windows. On unseen storms the CI only just excludes zero.
- **E beats this report's own regression arm B by 2.4 kt.** B uses a ResNet-34 on 3 frames with AdamW at
  4×10⁻⁴ and patience 5, and was probably undertrained (see Caveats). E's lower lr, longer fixed budget and L1
  loss do better.
  - L1 beats MSE for the recipe by 0.4 kt.

**H2 with CIs.** At ≥113 kt (36 windows, 6 storms, coarse intervals), the bias is:

| Arm | Bias (kt) | A − arm |
|---|---|---|
| A | −1.4 [−4.3, −0.2] | – |
| B | −2.8 [−11.6, +0.0] | [−0.4, +7.6] |
| E | −5.4 [−8.8, −2.5] | [+0.0, +5.6] |
| C | −18.3 | [+12.4, +30.1] |

- A is clearly less biased than untrained features.
- Against B the difference CI includes zero, and against E it only just reaches zero.
- H2 is therefore **not established** with storm-level uncertainty: the direction favours retrieval, but 6 storms
  cannot resolve it. With regression tuned, Version 2's nowcast at ≥113 kt reverses it; see `pdal_v2.md`, Follow-up.

## Figures

- `figures/v1/scatter_pred_vs_true.png`: predicted against best-track intensity, one panel per arm.
- `figures/v1/bias_by_category.png`, `figures/v1/bias_by_category_unseen.png`: bias by category per arm.
- `figures/v1/pca_embeddings.png`: 2-D PCA of validation embeddings, coloured by intensity, for A and C.

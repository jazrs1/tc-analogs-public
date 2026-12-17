# Version 2: analog forecasts of 24 h intensity change and rapid intensification

**Question.** Do PDAL-trained analogs, retrieved by nearest neighbour, forecast the next 24 h of intensity change
(ΔI24) and give useful rapid-intensification (RI) probabilities, compared with regression and simple baselines?

**Short answer on the 2023 validation storms.**
- **ΔI24 error.** PDAL + kNN has the lowest ΔI24 error: an MAE (mean absolute error) of 11.0 kt, against 12.3 kt
  for MSE regression, 13.1 kt for persistence and 15.3 kt for the 12 h trend. Its margin over untrained
  ImageNet features with the same kNN (11.4 kt) is small.
- **RI probabilities.** All learned arms beat the train-climatology RI rate modestly (Brier skill 0.11–0.16).
  None issues confident RI forecasts: almost no probability exceeds 0.5.
- **λ.** Making ΔI24 weigh more or less in the 2-D label changes ΔI24 MAE by under 0.2 kt.

These are validation numbers, with selection on the same storms (see Caveats). The 2024–2025 test split was not
used.

**Follow-up (2026-11-11), with both arms' learning rate tuned on the same budget.** See the "Follow-up" section
at the end.
- **ΔI24 error.** PDAL + kNN reaches 10.3 kt, against 11.6 kt for tuned MSE and 11.7 kt for frozen features. Its
  lead over both is beyond storm-bootstrap noise. The 95% CIs of the difference are [−2.0, −0.8] kt against
  MSE and [−1.9, −0.5] kt against the stronger frozen variant (raw features, 11.4 kt).
- **Nowcast.** PDAL is also ahead beyond noise.
- **RI probabilities.** They are skilful (ROC-AUC 0.90), but no better than tuned regression or frozen
  features beyond noise.
- **H2.** It does not hold once regression is tuned.
- **Seeds.** The "± 0.0" across seeds is genuine and not a bug.

Run 2026-11-10, branch `feature/v2`, code `tc_analogs.v2`, `v2_metrics` and `v2_report`. Outputs are under
`data/exports/pdal_v2/` (gitignored), and the figures are copied to `figures/v2/`.

## Setup

- **Data.** As in Version 1: the same windows (t−6 h to t+24 h at 3 h steps), the same land and status filters,
  the 3-frame input [t−6 h, t−3 h, t], and the same splits.
  - ΔI24 is the best-track intensity at t+24 h minus that at t.
  - RI means ΔI24 ≥ 30 kt.
- **Evaluation set.** Validation windows with best-track fixes at both t and t+24 h: 568 windows from 31 storms,
  40 of them RI. The train-split RI rate is 0.091 (552 of 6,091 windows); it is the reference for the Brier skill
  score.
- **Arms.**
  - **PDAL + kNN.** Model as Version 1 (ResNet-34, 256-d L2-normalized head, scale-invariant PDAL,
    storm-capped batches, rotation-only augmentation).
    - Label: 2-D, (z(I_t), λ·z(ΔI24)), z-scored with train-split statistics.
    - Retrieval: the k nearest train windows, at most one per storm, with inverse-distance weights. Products:
      ΔI24 and I_t (weighted means), P(RI) (weighted share of neighbours with ΔI24 ≥ 30 kt), and the top-3
      analogs.
    - Runs: λ = 1 with 3 seeds; λ = 0.5 and λ = 2 with seed 0.
  - **MSE regression + RI head.** Same backbone and input. The head outputs (z(I_t), z(ΔI24), RI logit); the loss
    is the sum of the two MSE terms and a binary cross-entropy for RI. 3 seeds.
  - **Frozen ImageNet + kNN.** Untrained ResNet-34 pooled features with the same kNN.
  - **Persistence.** ΔI24 = 0, and P(RI) = 0.
  - **12 h trend.** ΔI24 = 2 × (I_t − I_{t−12 h}), from HURDAT2 interpolated to t−12 h. Its RI "probability"
    is deterministic: 1 if the trend reaches 30 kt, else 0. In 9 windows t−12 h falls before the track starts,
    and the trend falls back to persistence.
- **Training.** AdamW, learning rate 4×10⁻⁴, batch 128 with at most 4 windows per storm, up to 30 epochs, early
  stopping (patience 5) on validation ΔI24 MAE over all filtered validation windows (kNN at k = 10 for PDAL).
  k was tuned in {5, 10, 20, 50} by validation ΔI24 MAE.

## Main results

568 evaluation windows. Mean ± std over 3 seeds where shown.

| Arm | ΔI24 MAE | ΔI24 RMSE | ΔI24 bias | Nowcast MAE | Brier | BSS |
|---|---|---|---|---|---|---|
| **PDAL λ=1 + kNN** | **11.0 ± 0.0** | **15.4 ± 0.2** | −0.0 ± 0.6 | 8.7 ± 0.6 | **0.055 ± 0.002** | **+0.158 ± 0.028** |
| MSE regression + RI head | 12.3 ± 0.8 | 16.6 ± 0.8 | +4.8 ± 1.3 | 12.6 ± 0.6 | 0.059 ± 0.005 | +0.105 ± 0.079 |
| Frozen ImageNet + kNN | 11.4 | 15.7 | +2.3 | 9.4 | 0.057 | +0.141 |
| 12 h trend | 15.3 | 22.7 | +3.8 | – | 0.132 | −1.005 |
| Persistence | 13.1 | 18.2 | −0.5 | – | 0.070 | −0.069 |
| PDAL λ=0.5 + kNN (seed 0) | 10.9 | 15.4 | +0.1 | 7.6 | 0.057 | +0.136 |
| PDAL λ=2 + kNN (seed 0) | 10.8 | 15.3 | +0.9 | 9.9 | 0.057 | +0.139 |

ΔI24 MAE, bias and RMSE are in kt. BSS is the Brier skill score against the train-split RI rate (0.091).

**RI at the 50% threshold** (40 RI windows):

| Arm | Hit rate (POD) | False-alarm ratio | False-alarm rate (POFD) |
|---|---|---|---|
| PDAL λ=1 + kNN | 0.02 ± 0.01 | 0.25 ± 0.25 | 0.001 ± 0.001 |
| MSE regression + RI head | 0.07 ± 0.05 | 0.57 ± 0.07 | 0.008 ± 0.007 |
| Frozen ImageNet + kNN | 0.03 | 0.00 | 0.000 |
| 12 h trend (0/1) | 0.33 | 0.79 | 0.091 |

At 50%, almost every model forecast is "no RI": with a 9% base rate, kNN shares rarely exceed one half. The
reliability diagram (`figures/v2/reliability_ri.png`) shows the PDAL probabilities follow the diagonal up to
about 0.5, where only a few windows remain. A lower decision threshold would suit these probabilities.

**By basin** (ΔI24, kt):

| Arm | Atlantic MAE (n = 321) | East Pacific MAE (n = 247) | Atlantic bias | East Pacific bias |
|---|---|---|---|---|
| PDAL λ=1 + kNN | 8.6 ± 0.2 | 14.2 ± 0.2 | −0.3 ± 0.7 | +0.3 ± 0.7 |
| MSE regression + RI head | 10.3 ± 0.8 | 15.0 ± 0.9 | +3.9 ± 1.5 | +5.9 ± 1.2 |
| Frozen ImageNet + kNN | 9.2 | 14.4 | +2.1 | +2.6 |
| 12 h trend | 13.1 | 18.1 | +3.4 | +4.3 |
| Persistence | 10.7 | 16.3 | −0.7 | −0.4 |

**By the observed tendency of ΔI24** (MAE / bias, kt):

| Arm | Intensifying (> +5; n = 161) | Steady (±5; n = 227) | Weakening (< −5; n = 180) |
|---|---|---|---|
| PDAL λ=1 + kNN | 15.7 / −14.5 | 6.3 / +0.4 | 12.8 / +12.3 |
| MSE regression + RI head | 12.8 / −11.0 | 6.8 / +5.0 | 18.9 / +18.6 |
| Frozen ImageNet + kNN | 14.3 / −13.3 | 5.6 / +2.5 | 16.2 / +16.1 |
| Persistence | 21.9 / −21.9 | 3.4 / +0.3 | 17.5 / +17.5 |

Every learned arm pulls toward small changes: intensifying windows are under-forecast and weakening ones
over-forecast. PDAL is the most even across the two, and regression the least.

**By Saffir–Simpson category at t** (ΔI24 MAE / bias, kt):

| Arm | TS (370) | C1 (83) | C2 (43) | C3 (36) | C4 (35) | C5 (1) |
|---|---|---|---|---|---|---|
| PDAL λ=1 + kNN | 8.9 / −0.6 | 14.2 / −2.0 | 17.1 / +1.4 | 16.8 / +8.9 | 11.9 / −1.1 | 22.4 / +22.4 |
| MSE regression + RI head | 10.0 / +3.5 | 16.5 / +3.0 | 18.6 / +7.5 | 17.9 / +14.8 | 12.9 / +7.6 | 35.3 / +35.3 |
| Persistence | 10.5 / −2.9 | 18.3 / −5.1 | 22.2 / +5.7 | 15.6 / +12.2 | 14.1 / +12.7 | 45.0 / +45.0 |

The seed spread for these is in `data/exports/pdal_v2/results_tables.md`.

**λ and k.** ΔI24 MAE on all filtered validation windows (seed 0): λ = 0.5 gives 11.21 kt, λ = 1 gives 11.07 kt
and λ = 2 gives 11.06 kt. λ = 2 is nominally best, but by 0.003 kt, which is a tie; λ = 0.5 trades ΔI24 skill for
a better nowcast (7.6 against 8.7–9.9 kt). Chosen k: 20, 20 and 50 for the λ = 1 seeds, 20 for λ = 0.5, 50 for
λ = 2, and 20 for frozen features.

**Example** (`figures/v2/example_analogs.png`). The query is the validation window with the largest observed
ΔI24: Lee (AL132023) at 2023-09-07 06Z, 75 kt, which intensified by +70 kt. Its top three analogs are Michael
2018 (+25 kt), Hilary 2017 (−10 kt) and Larry 2021 (+15 kt). The forecast is +20 kt with P(RI) 0.33: the analogs
point in the right direction but cannot reach an extreme event.

## Hypotheses

**Update 2026-11-12.** H3 is now defined as "the fraction of analogs that underwent RI is a calibrated RI
probability" and is evaluated in `h3_calibration.md`: partly supported. H1 is now worded (John):
"Analog retrieval from PDAL embeddings forecasts 24 h intensity change better than persistence and than an MSE
regression model with the same backbone." Frozen features and the trend are reported as additional baselines.
The readings below are kept as the record of that time.

H1 and H3 were not defined in anything I received. My readings are marked **(my reading — confirm)**, each with
the number its verdict rests on, so the verdict can be re-judged under the intended definition.

- **H1 (my reading — confirm): PDAL analogs forecast ΔI24 better than regression and the simple baselines.**
  **Supported against regression and the baselines; only marginal against untrained features.**
  - ΔI24 MAE: 11.0 ± 0.0 kt for PDAL λ=1, against 12.3 ± 0.8 for MSE, 13.1 for persistence, 15.3 for the trend
    and 11.4 for frozen ImageNet features.
- **H2 (as defined for Version 1): retrieval underestimates major hurricanes less than regression.**
  **Not supported for the nowcast in Version 2.**
  - Nowcast bias at ≥113 kt (36 windows, 6 storms): −11.9 ± 3.0 kt for PDAL λ=1 against −11.6 ± 8.4 for MSE.
    Adding ΔI24 to the label cost PDAL the Version 1 advantage (−1.4 kt there).
  - For ΔI24 at ≥113 kt the retrieval bias is far smaller: −0.4 ± 0.7 against +8.4 ± 1.6 kt for MSE.
- **H3 (my reading — confirm): analog RI probabilities are skilful, and better than a regression RI head.**
  **Weakly supported.**
  - BSS: +0.158 ± 0.028 for PDAL against +0.105 ± 0.079 for MSE and +0.141 for frozen features.
  - The probabilities are reasonably reliable below 0.5 but almost never confident: the hit rate at 50% is
    0.02, from 40 RI windows.

## Caveats

- **Selection and reporting share the validation split.** Early stopping, k and λ were all chosen on the 2023
  storms that the metrics are reported on, so every learned arm's numbers are optimistic. Only the final
  2024–2025 test run can confirm them.
- **Small samples.** 40 RI windows and 36 windows at ≥113 kt (6 storms, 20 of the windows from Dora, EP052023),
  with one Category 5 window. Per-category numbers above C2 rest on a handful of storms.
- **Short training.** Runs stopped after 7–21 epochs (best epochs 2–16; 1.4–6.8 min each). PDAL's validation ΔI24 MAE moved only from about
  12.5 to 11.6 kt during training, and regression's swung by 3–10 kt between epochs, so its patience-5 stop is
  noisy. The learning rate (4×10⁻⁴, from the PDAL paper) was not tuned for either arm.
- **RI head imbalance.** The regression RI head is trained with an unweighted cross-entropy at a 9% base rate.
- **k chosen by ΔI24 MAE.** k is chosen by ΔI24 MAE, not by Brier score, so the RI probabilities use a k picked
  for a different target.
- **Trend baseline's RI forecast is 0/1.** Its Brier score is not a probabilistic comparison.
- **Same small-change pull as Version 1.** All learned arms pull toward small ΔI24 (−14.5 kt bias on
  intensifying windows for PDAL).

## Figures

- `figures/v2/reliability_ri.png`: RI reliability diagram (10 bins, seeds pooled) with forecast counts.
- `figures/v2/example_analogs.png`: one validation query beside its top-3 analogs.

## Follow-up: fair baselines and sharper retrieval

Run 2026-11-11 on branch `feature/v2`, using `tc_analogs.v2b`, `v2b_metrics` and `v2b_report`. Outputs are under
`data/exports/pdal_v2b/` (gitignored); the full tables, including both basins, are in `results_tables.md` there,
and the figures are copied to `figures/v2b/`. As before this is validation only, and every lr, k and weighting
choice was made on the same 2023 storms, so all trained arms remain optimistic. The 2024–2025 test split was not
read.

### Seed check: "11.0 ± 0.0" is real, not a seeding bug

- **The seeds really differ.** The three V2 PDAL λ=1 seeds have different weights (different checkpoint hashes)
  and different forecasts:
  - forecasts correlate 0.76–0.79 between seeds, with a mean absolute difference of 4.7–5.1 kt per window;
  - the three seeds never pick the same top-3 analogs for a window (shared in 0.0% of windows).
- **Their errors on the evaluation windows just happen to agree.** Per-seed ΔI24 MAE on the 568 eval windows is
  10.982, 11.056 and 11.017 kt (std 0.037), and still 10.982, 11.056 and 11.023 with k fixed at 20. On all 1,431
  filtered validation windows the spread is larger: 11.066, 11.376 and 11.117.
- **Why the spread is so small.** Averaging 20–50 storm-deduplicated neighbours pulls every seed toward the same
  smooth, shrunk forecast. The forecast standard deviation is 9.0–9.7 kt against 18.2 kt observed, so
  window-level disagreements average out in the MAE.
- **No fix was needed.** Seeding (torch, numpy, the sampler's generator) was already correct.
- **The original runs stopped early.** Seeds 1 and 2 stopped at epochs 12 and 8 (best epochs 7 and 3), so the
  learning rate and schedule were tuned below.

### Tuning and arms

- **Learning-rate grid.** Both arms got the same budget: lr ∈ {1e-4, 3e-4, 1e-3}, seed 0, AdamW, one epoch of
  linear warmup, then cosine decay to zero at epoch 40, patience 8. Selection was by the best-epoch validation
  ΔI24 MAE over all filtered validation windows (kNN k = 10 for PDAL).

  | Arm | lr 1e-4 | lr 3e-4 | lr 1e-3 | Chosen |
  |---|---|---|---|---|
  | MSE + RI head | 11.83 (best epoch 9 of 17) | **11.45** (21 of 29) | 11.98 (13 of 21) | 3e-4 |
  | PDAL λ=1 | **10.52** (13 of 21) | 10.82 (12 of 20) | 12.27 (4 of 12) | 1e-4 |

  Seeds 1 and 2 then ran at each arm's chosen lr, with the seed-0 tuning run reused as seed 0. Best epochs were
  PDAL 13, 3 and 12 and MSE 21, 26 and 13; runs took 4–9 min each.
- **Retrieval grid.** Saved embeddings, no retraining: k ∈ {3, 5, 10, 20, 50} × {inverse-distance (IDW),
  softmax exp(−d/τ) with τ ∈ {0.02, 0.05, 0.1, 0.2}}.
  - Run for the 3 tuned PDAL seeds and for frozen ImageNet features.
  - Frozen features were L2-normalized so that τ means the same thing for both: PDAL embeddings are already unit
    length, while raw frozen distances are in the tens.
  - The setting with the lowest mean selection MAE was used for the main table.

  ΔI24 MAE / Brier / ROC-AUC on the 568 eval windows (PDAL: mean of 3 seeds):

  | PDAL | k=3 | k=5 | k=10 | k=20 | k=50 |
  |---|---|---|---|---|---|
  | IDW | 11.44 / 0.067 / 0.690 | 11.07 / 0.063 / 0.749 | 10.59 / 0.059 / 0.799 | 10.31 / 0.057 / 0.865 | 10.30 / 0.056 / 0.901 |
  | softmax τ=0.02 | 11.61 / 0.070 / 0.688 | 11.16 / 0.066 / 0.748 | 10.78 / 0.062 / 0.796 | 10.56 / 0.060 / 0.859 | 10.51 / 0.059 / 0.889 |
  | softmax τ=0.05 | 11.47 / 0.068 / 0.690 | 11.06 / 0.063 / 0.749 | 10.61 / 0.059 / 0.798 | 10.34 / 0.057 / 0.865 | 10.28 / 0.056 / 0.898 |
  | softmax τ=0.1 | 11.44 / 0.067 / 0.690 | 11.07 / 0.063 / 0.749 | 10.59 / 0.059 / 0.799 | 10.31 / 0.057 / 0.865 | **10.27 / 0.056 / 0.899** |
  | softmax τ=0.2 | 11.44 / 0.067 / 0.690 | 11.08 / 0.063 / 0.749 | 10.59 / 0.059 / 0.799 | 10.31 / 0.057 / 0.865 | 10.29 / 0.056 / 0.900 |

  | Frozen (L2-normalized) | k=3 | k=5 | k=10 | k=20 | k=50 |
  |---|---|---|---|---|---|
  | IDW | 13.21 / 0.069 / 0.740 | 12.16 / 0.062 / 0.776 | 11.87 / 0.058 / 0.846 | 11.79 / 0.058 / 0.847 | 12.06 / 0.059 / 0.865 |
  | softmax τ=0.02 | 13.50 / 0.073 / 0.738 | 12.55 / 0.066 / 0.765 | 12.09 / 0.061 / 0.835 | 11.87 / 0.059 / 0.847 | 11.82 / 0.058 / 0.866 |
  | softmax τ=0.05 | 13.25 / 0.070 / 0.740 | 12.19 / 0.062 / 0.774 | 11.87 / 0.058 / 0.846 | **11.69 / 0.058 / 0.850** | 11.85 / 0.057 / 0.871 |
  | softmax τ=0.1 | 13.21 / 0.070 / 0.740 | 12.15 / 0.062 / 0.776 | 11.86 / 0.058 / 0.846 | 11.74 / 0.058 / 0.847 | 11.96 / 0.058 / 0.867 |
  | softmax τ=0.2 | 13.20 / 0.069 / 0.740 | 12.16 / 0.062 / 0.776 | 11.87 / 0.058 / 0.846 | 11.77 / 0.058 / 0.847 | 12.03 / 0.059 / 0.865 |

  **Sharper retrieval does not help.** Small k or small τ makes every metric worse. The chosen settings (PDAL
  k = 50, softmax τ = 0.1; frozen k = 20, τ = 0.05) are within 0.05 kt of plain IDW at the same k. With
  unit-length embeddings and neighbours at similar distances, softmax with τ ≥ 0.05 weights about like IDW. More
  neighbours help most, especially ROC-AUC, which rises from 0.69 at k = 3 to 0.90 at k = 50.

### Main table with storm-bootstrap CIs

568 eval windows, 31 storms, 40 RI windows (from 12 storms). Arms with 3 seeds show the seed mean ± seed std.

- **Confidence intervals.** Brackets are 95% percentile intervals from 1,000 bootstrap resamples of whole storms,
  with the same resamples used for every arm. Each resample averages the 3 seeds' metric.
- **Definitions.**
  - "Skill" is 1 − MAE / MAE(persistence).
  - "RI-case MAE" is the ΔI24 MAE on windows that had RI (observed ΔI24 ≥ 30 kt).
  - "SD" is the standard deviation of the forecasts; it is 18.2 kt for the observations.

| Arm | ΔI24 MAE (kt) | Skill vs persistence | RI-case MAE (kt) | SD (kt) | Nowcast MAE (kt) | Brier | BSS | ROC-AUC | AP |
|---|---|---|---|---|---|---|---|---|---|
| **PDAL λ=1 tuned + kNN** | **10.3 ± 0.2** [8.2, 12.5] | **+0.22** [+0.12, +0.30] | 31.1 [26.4, 34.5] | 9.9 | **6.8 ± 0.3** [5.5, 8.3] | **0.056** [0.030, 0.083] | **+0.16** [+0.07, +0.24] | **0.90** [0.85, 0.95] | 0.31 [0.19, 0.47] |
| MSE + RI head, tuned | 11.6 ± 0.1 [9.5, 13.9] | +0.11 [−0.01, +0.22] | **25.3** [20.5, 28.9] | 10.8 | 9.3 ± 1.0 [8.6, 10.1] | 0.060 [0.034, 0.089] | +0.09 [−0.08, +0.22] | 0.89 [0.84, 0.93] | **0.34** [0.21, 0.48] |
| Frozen ImageNet + kNN | 11.7 [9.7, 13.7] | +0.11 [+0.01, +0.18] | 31.0 [26.7, 34.3] | 8.4 | 9.5 [8.3, 10.6] | 0.057 [0.035, 0.081] | +0.13 [−0.02, +0.21] | 0.85 [0.79, 0.91] | 0.31 [0.16, 0.46] |
| Persistence | 13.1 [10.3, 16.0] | 0 | 43.8 [39.2, 47.8] | 0 | – | 0.070 [0.035, 0.110] | −0.07 | 0.50 | 0.07 |
| 12 h trend | 15.3 [12.6, 18.3] | −0.17 [−0.26, −0.09] | 26.8 [22.7, 29.9] | 20.7 | – | 0.132 [0.080, 0.185] | −1.00 | 0.62 [0.52, 0.70] | 0.12 [0.05, 0.20] |
| *For reference: V2 PDAL, untuned* | 11.0 ± 0.0 [8.7, 13.3] | +0.16 | 32.0 | 9.4 | 8.7 ± 0.6 | 0.055 | +0.16 | 0.86 | 0.32 |
| *V2 MSE, untuned* | 12.3 ± 0.8 [10.2, 14.5] | +0.06 | 29.2 | 7.9 | 12.6 ± 0.6 | 0.059 | +0.11 | 0.85 | 0.29 |
| *V2 frozen, raw features, IDW* | 11.4 [9.2, 13.7] | +0.13 | 31.4 | 7.8 | 9.4 | 0.057 | +0.14 | 0.86 | 0.33 |

Paired difference, tuned PDAL minus each arm, with 95% storm-bootstrap CIs. For MAE and Brier, negative means
PDAL is better; for ROC-AUC, positive means PDAL is better.

| PDAL − arm | ΔI24 MAE (kt) | Nowcast MAE (kt) | Brier | ROC-AUC |
|---|---|---|---|---|
| MSE, tuned | **−1.36 [−1.98, −0.79]** | **−2.48 [−3.81, −1.21]** | −0.004 [−0.010, +0.001] | +0.007 [−0.015, +0.031] |
| Frozen ImageNet (grid best, L2-normalized) | **−1.42 [−2.25, −0.48]** | **−2.67 [−3.68, −1.63]** | −0.002 [−0.008, +0.005] | **+0.049 [+0.004, +0.109]** |
| Frozen ImageNet (raw features, IDW k=20; the stronger variant) | **−1.18 [−1.87, −0.54]** | **−2.62 [−3.93, −1.45]** | −0.001 [−0.006, +0.005] | +0.038 [−0.003, +0.085] |
| Persistence | **−2.85 [−4.42, −1.32]** | – | **−0.015 [−0.027, −0.004]** | **+0.40 [+0.35, +0.45]** |
| 12 h trend | **−5.03 [−6.46, −3.70]** | – | **−0.076 [−0.111, −0.044]** | **+0.28 [+0.19, +0.40]** |

- **Tuning helped both arms, so the comparison is now fair.** MSE improved from 12.3 to 11.6 kt, and PDAL from
  11.0 to 10.3 kt.
  - PDAL still beats tuned MSE by 1.4 kt on ΔI24 MAE, and the 95% CI excludes zero.
  - On the nowcast it beats tuned MSE by 2.5 kt; its nowcast MAE falls from 8.7 to 6.8 kt, close to Version 1's
    6.3 kt.
- **PDAL beats frozen features beyond storm-sampling noise on ΔI24 and nowcast, but not on RI.** This holds for
  both frozen variants.
  - The raw-feature variant from Version 2 is the stronger one: 11.4 kt, against 11.7 for the L2-normalized grid
    best, because the τ grid normalized the features.
  - Against the raw variant, the ΔI24 MAE difference is −1.18 [−1.87, −0.54] kt and the nowcast difference
    −2.62 [−3.93, −1.45] kt; both exclude zero.
  - For RI, the Brier differences include zero against both variants. The ROC-AUC lead (+0.04 to +0.05)
    excludes zero only against the weaker, normalized variant.
  - The Brier difference with MSE also includes zero.
- **Every learned forecast is shrunk toward the mean.** The forecast SD is 8–11 kt against 18 kt observed. On the
  40 RI windows the ΔI24 error is 25–31 kt.
  - Regression, the least shrunk, has the lowest RI-case MAE (25.3 kt), but its CI overlaps PDAL's.
  - Persistence's 43.8 kt RI-case MAE shows how much of the RI signal every arm misses.
- **RI ranking.** PDAL, MSE and frozen features all rank RI windows well (ROC-AUC 0.85–0.90) and well above the
  12 h trend. Average precision is 0.31–0.34, against a base rate of 0.07, for all three. See
  `figures/v2b/roc_pr_ri.png`.
- **RI threshold.** Choosing the threshold on these same windows by F1 is optimistic. At those thresholds:

  | Arm | Threshold (per seed) | Hit rate | False-alarm ratio | POFD | F1 |
  |---|---|---|---|---|---|
  | PDAL | 0.06–0.11 | 0.84 | 0.69 | 0.14 | 0.45 |
  | MSE | 0.06–0.15 | 0.60 | 0.64 | 0.09 | 0.44 |
  | Frozen features | 0.21 | 0.70 | 0.68 | 0.11 | 0.44 |

  - POFD is the false-alarm rate: the share of non-RI windows flagged as RI.
  - At 50%, PDAL's hit rate is 0.00. The retrieval probabilities top out near 0.5 (`figures/v2b/reliability_ri_best.png`),
    so a usable RI alert from analogs needs a threshold around 0.1.
  - Where they are populated (below 0.5), PDAL's probabilities lie close to the diagonal.
- **By basin.** The ΔI24 MAE ordering is the same in each basin.

  | Basin | Windows (storms, RI) | PDAL | MSE | Frozen | Persistence | PDAL − MSE | PDAL − frozen |
  |---|---|---|---|---|---|---|---|
  | Atlantic | 321 (17 storms, 11 RI) | 8.0 | 9.6 | 9.6 | 10.7 | −1.52 [−2.16, −0.88] | −1.58 [−2.20, −0.75] |
  | East Pacific | 247 (14 storms, 29 RI) | 13.2 | 14.3 | 14.4 | 16.3 | −1.16 [−2.17, −0.23] | −1.22 [−2.99, +0.18] |

  - In the East Pacific, the difference from the normalized frozen variant includes zero, but the difference from
    the stronger raw variant does not: −1.24 [−2.73, −0.16]. In the Atlantic, the difference from raw features is
    −1.13 [−1.70, −0.49].
  - Nowcast: PDAL beats MSE and frozen features beyond noise in both basins.
  - Brier: PDAL beats MSE only in the East Pacific (−0.007 [−0.012, −0.001]).
  - The Atlantic RI metrics rest on 11 RI windows; 8 of the 1,000 resamples drew no RI case and were dropped.

### Bias at ≥113 kt with CIs

36 windows from 6 storms, 20 of them from Dora, so these intervals are coarse.

| Quantity | PDAL tuned | MSE tuned | Frozen | PDAL − MSE |
|---|---|---|---|---|
| Nowcast bias (kt) | −6.4 [−7.6, −4.5] | −0.8 [−3.1, +0.4] | −18.4 [−32.6, −13.6] | −5.6, CI [−6.7, −2.4] |
| ΔI24 bias (kt) | −1.1 [−8.4, +13.8] | +5.1 [−2.2, +21.4] | +7.6 [−0.3, +25.8] | −6.2, CI [−10.1, −3.3] |

### Hypotheses restated with the CIs

- **H1 (my reading — confirm: PDAL analogs forecast ΔI24 better than regression and simple baselines).**
  **Supported, now including untrained features.** With both arms tuned on the same budget, PDAL's ΔI24 MAE is:
  - 1.4 kt [0.8, 2.0] below MSE;
  - 1.2 kt [0.5, 1.9] below the stronger frozen-feature variant (raw ImageNet features with IDW);
  - 2.9 kt below persistence.

  The frozen-feature margin holds in each basin separately.
- **H2 (retrieval underestimates major hurricanes less than regression).** **Not supported once regression is
  tuned.**
  - Version 2 nowcast at ≥113 kt: tuned MSE is the less biased arm (−0.8 against −6.4 kt; difference CI
    [−6.7, −2.4]).
  - Version 1 (next section): A's −1.4 kt against B's −2.8 kt has a difference CI of [−0.4, +7.6], which includes
    zero.
  - Only the ΔI24 forecast at ≥113 kt still favours retrieval: MSE over-forecasts intensification there (+5.1 kt)
    and PDAL does not (−1.1 kt). That also rests on 6 storms.
- **H3 (my reading — confirm: analog RI probabilities are skilful and better than a regression RI head).**
  **Skilful, yes; better than regression, not shown.**
  - PDAL's BSS is +0.16 [+0.07, +0.24], with ROC-AUC 0.90.
  - Against tuned MSE, the Brier difference is −0.004 [−0.010, +0.001] and the AUC difference
    +0.007 [−0.015, +0.031]; both include zero.
  - Against frozen features, neither Brier nor AUC is resolved against the stronger raw variant (AUC +0.04
    [−0.003, +0.085]). PDAL training does not yet show an RI benefit beyond noise.

### Arm E: the intensity project's recipe on the analog data (Version 1)

Arm E separates data from method. It is hurricane-intensity's `scripts/train.py` recipe trained on exactly arms
A/B's train windows and evaluated on the same 568 Version 1 windows. Results are in the Version 1 report
(`pdal_v1.md`, "Arm E"). In short:
- **E is much better than the frozen ensemble D.** On the 478 windows from storms D never saw, E's MAE is 6.7 kt
  against D's 8.6. Most of D's gap to PDAL is therefore data and domain: the analog split's Atlantic and East
  Pacific training storms.
- **PDAL still beats E by 0.6 kt** (CI [0.2, 1.1] on all windows). E underestimates majors more (−5.4 kt at
  ≥113 kt against −1.4).

### Follow-up caveats

- **Same validation reuse as before, now with more choices.** lr, epoch, k and weighting were all picked on the
  2023 storms, and so were the F1 thresholds. The bootstrap CIs cover storm sampling, not this selection.
- **The cosine schedule only partly ran.** With patience 8, the final runs stopped at epochs 11–34 of the
  40-epoch horizon. By the stop, the learning rate had fallen to between 85% of its peak (stopped at epoch 11)
  and 6% (stopped at epoch 34). The PDAL runs stopped at epochs 11–21, at about 50–85% of peak, so they never
  reached the low-learning-rate tail.
- **One learning rate tested per seed budget.** The grid used seed 0 only. PDAL seed 1 still stopped early (best
  epoch 3 of 11).
- **Lower RAM footprint.** Other applications held about 63–69% of the 31 GB of RAM. The first launch stopped
  cleanly at 90% during its first evaluation pass, before any job had started. The queue was then rerun with
  data loading in the main process (`TC_ANALOGS_WORKERS=0`, below the cap of 2) and with the 0.9 GB land mask
  released after filtering. Peak system RAM then reached 84.2%, under the 88% stop, with no pauses.

### Follow-up figures

- `figures/v2b/roc_pr_ri.png`: RI ROC and precision-recall curves for tuned PDAL, tuned MSE, frozen features and
  the trend; thin lines are the other seeds.
- `figures/v2b/reliability_ri_best.png`: RI reliability for the chosen settings, seeds pooled, with forecast
  counts.

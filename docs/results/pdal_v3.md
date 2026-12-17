# Version 3: ablations, frozen configuration and the NHC reference

**Validation only.** Run 2026-11-12 on branch `feature/v2`, using `tc_analogs.v3`, `v3_report` and `ofcl`. Outputs
are under `data/exports/pdal_v3/` (gitignored). The 2024–2025 test split was not read.

**Short answer.**
- **No ablation beats the tuned base on ΔI24 beyond storm-sampling noise,** so the frozen configuration is the base
  (`frozen_config.md`).
- **Two changes hurt ΔI24:** dropping ΔI24 from the label and using a triplet loss.
- **λ = 0.5 helps the nowcast and RI Brier** but not ΔI24.
- **NHC's official forecast is much better on ΔI24** (6.95 kt against 10.16 for PDAL on the same windows) but
  ranks RI cases worse (ROC-AUC 0.74 against 0.90).

## Ablations

PDAL at lr 1×10⁻⁴, warmup + cosine schedule over 40 epochs, patience 8, with k = 50 inverse-distance retrieval.
Each row changes one thing from the base and runs 3 seeds. The setup:
- **Evaluation set.** 568 eval-eligible windows, 31 storms, 40 RI.
- **Values.** Seed mean ± seed std, with [95% storm-bootstrap CI, 1,000 resamples].
- **Selection MAE.** ΔI24 MAE on all 1,431 filtered validation windows.
- **Single frame.** The frame at t is copied into all three input channels.
- **Triplet loss** (my definition, since the paper's assumes identical coordinates).
  - Batch-all, margin 0.2.
  - Positives are windows with 2-D label distance < 0.25, negatives ≥ 0.5, in z-units.
  - Same kNN retrieval.

| Configuration | ΔI24 MAE (kt) | Nowcast MAE (kt) | RI Brier | RI ROC-AUC | Selection ΔI24 MAE (kt) | Best epochs |
|---|---|---|---|---|---|---|
| **Base:** 2-D label, λ=1, 3 frames, scale-invariant PDAL | 10.30 ± 0.24 [8.19, 12.53] | 7.19 ± 0.32 [5.70, 8.80] | 0.0555 [0.030, 0.083] | 0.901 [0.847, 0.946] | 10.37 ± 0.30 | 13, 3, 12 |
| Label: 1-D (intensity only) | 11.56 ± 0.19 [9.41, 13.68] | 6.61 ± 0.33 | 0.0573 | 0.867 | 11.85 ± 0.20 | 4, 13, 5 |
| Input: single frame t | 10.31 ± 0.09 [8.24, 12.29] | 7.83 ± 0.01 | 0.0530 | 0.886 | 10.56 ± 0.07 | 22, 15, 18 |
| λ = 0.5 | 10.24 ± 0.29 [8.16, 12.40] | 6.60 ± 0.24 | 0.0515 | 0.906 | 10.46 ± 0.35 | 14, 30, 4 |
| λ = 2 | 10.43 ± 0.16 [8.19, 12.65] | 9.23 ± 0.31 | 0.0546 | 0.880 | 10.64 ± 0.02 | 7, 11, 6 |
| Loss: plain PDAL (eq. 1) | 10.30 ± 0.14 [8.12, 12.68] | 7.37 ± 0.08 | 0.0526 | 0.901 | 10.43 ± 0.15 | 10, 6, 15 |
| Loss: absolute PDAL (eq. 5) | 10.32 ± 0.04 [8.20, 12.44] | 6.88 ± 0.16 | 0.0545 | 0.878 | 10.53 ± 0.04 | 15, 20, 17 |
| Loss: triplet | 10.71 ± 0.23 [8.45, 12.90] | 7.65 ± 1.03 | 0.0549 | 0.882 | 11.14 ± 0.23 | 13, 1, 13 |

Paired differences, configuration − base, with 95% storm-bootstrap CIs. For MAE and Brier, negative means the
configuration is better; for ROC-AUC, positive means it is better. **Bold** CIs exclude zero.

| Configuration | ΔI24 MAE (kt) | Nowcast MAE (kt) | RI Brier | RI ROC-AUC |
|---|---|---|---|---|
| Label: 1-D | **+1.25 [+0.68, +1.76]** | −0.58 [−1.24, +0.05] | +0.0018 [−0.0026, +0.0056] | −0.033 [−0.067, +0.001] |
| Input: single frame | +0.00 [−0.57, +0.46] | **+0.64 [+0.19, +1.09]** | −0.0025 [−0.0084, +0.0027] | −0.015 [−0.073, +0.028] |
| λ = 0.5 | −0.06 [−0.36, +0.19] | **−0.60 [−1.09, −0.18]** | **−0.0040 [−0.0081, −0.0007]** | +0.005 [−0.025, +0.031] |
| λ = 2 | +0.12 [−0.14, +0.35] | **+2.04 [+1.08, +3.24]** | −0.0008 [−0.0044, +0.0026] | −0.021 [−0.061, +0.011] |
| Loss: plain PDAL | +0.00 [−0.31, +0.32] | +0.18 [−0.13, +0.57] | −0.0028 [−0.0067, +0.0006] | +0.000 [−0.020, +0.021] |
| Loss: absolute PDAL | +0.02 [−0.39, +0.36] | **−0.31 [−0.63, −0.03]** | −0.0010 [−0.0038, +0.0014] | **−0.022 [−0.039, −0.002]** |
| Loss: triplet | **+0.41 [+0.06, +0.70]** | **+0.46 [+0.16, +0.81]** | −0.0006 [−0.0043, +0.0025] | −0.019 [−0.047, +0.009] |

### What the ablations show

- **The ΔI24 label matters.** With intensity alone, retrieval still finds visually similar storms but loses
  1.25 kt of ΔI24 accuracy. Its nowcast is no worse: −0.58 kt, with a CI that includes zero.
- **λ trades nowcast against ΔI24 only weakly.**
  - Weighting ΔI24 more (λ = 2) costs 2 kt of nowcast and gains nothing on ΔI24.
  - Weighting it less (λ = 0.5) helps the nowcast and Brier without hurting ΔI24.
- **History frames help the nowcast, not ΔI24.** With one frame, ΔI24 is unchanged and the nowcast is 0.64 kt worse.
  The 6 h of history does not carry the intensity-change signal the model uses.
- **The PDAL variant hardly matters,** although plain and absolute PDAL must fit unit-length embedding distances to
  z-scored label distances.
  - Plain and absolute PDAL match the scale-invariant loss on ΔI24.
  - Absolute PDAL ranks RI slightly worse (ROC-AUC −0.022).
- **Triplet loss is worse on ΔI24 and nowcast.** This matches the PDAL paper's finding that a ranking objective
  preserves label geometry less well.
- **No ablation changes RI ranking much.** ROC-AUC stays at 0.87–0.91.

## Does PDAL matter? Retrieval from the MSE network's own features

**Validation only, no training** (`tc_analogs.v3_mse_knn`, 2026-11-12).
- **Setup.** The 3 tuned MSE regression checkpoints (the pinned baseline set) give penultimate-layer features: the
  256-d ReLU output of the head, L2-normalized, for the train and validation windows.
- **Retrieval.** It is the frozen configuration's: k = 50, inverse-distance weights, one window per storm, from a
  train-only database.
- **Windows.** 568 eval windows (31 storms, 40 RI). Values are the 3-seed mean [95% storm-bootstrap CI].

| Arm | ΔI24 MAE (kt) | Nowcast MAE (kt) | RI Brier | RI ROC-AUC | MAE on RI cases (kt) |
|---|---|---|---|---|---|
| PDAL + kNN (frozen) | 10.30 [8.19, 12.53] | 7.19 [5.70, 8.80] | 0.0555 [0.030, 0.083] | 0.901 [0.847, 0.946] | 31.2 |
| MSE features + kNN | 10.52 [8.26, 12.82] | 7.33 [6.01, 8.70] | 0.0555 [0.031, 0.084] | 0.875 [0.812, 0.932] | 29.1 |
| MSE regression head (direct) | 11.63 [9.52, 13.89] | 9.30 [8.59, 10.07] | 0.0598 [0.034, 0.089] | 0.892 [0.840, 0.934] | 25.3 |

Paired PDAL − arm differences (negative MAE or Brier, or positive AUC, means PDAL is better):

| Arm | ΔI24 MAE | Nowcast MAE | RI Brier | RI ROC-AUC |
|---|---|---|---|---|
| MSE features + kNN | −0.21 [−0.55, +0.14] | −0.14 [−0.47, +0.23] | +0.0000 [−0.0040, +0.0042] | +0.026 [−0.004, +0.057] |
| MSE regression head | **−1.33 [−1.98, −0.74]** | **−2.10 [−3.66, −0.56]** | −0.0043 [−0.0100, +0.0004] | +0.009 [−0.014, +0.032] |

Spearman correlation between pairwise embedding distance and pairwise label distance. It is computed over all
pairs of the 568 eval windows, with label (z(I_t), z(ΔI24)) from train statistics (the PDAL label, λ = 1):

| Embedding | Spearman ρ (per seed) |
|---|---|
| PDAL | **0.707** (0.715, 0.687, 0.718) |
| MSE penultimate features | 0.664 (0.685, 0.649, 0.657) |
| Frozen ImageNet features (raw) | 0.452 |

**Reading.**
- **Most of PDAL's advantage over the regression head comes from retrieval, not from the PDAL loss.** Retrieval
  over the MSE network's own features recovers 1.1 of PDAL's 1.33 kt ΔI24 lead over the regression head, and
  almost all of its nowcast lead.
- **PDAL against MSE-feature retrieval is within noise on every metric.** PDAL is ahead by 0.21 kt on ΔI24 and
  0.026 on AUC, with CIs that include zero.
- **PDAL preserves label geometry better.** Its Spearman ρ is 0.71 against 0.66 for MSE features and 0.45 for
  untrained features. But that edge does not turn into a resolved forecast gain on 31 storms.
- **Training on the label matters a lot.** Both trained embeddings are far better than untrained features.
- **The comparison leans toward PDAL.** k, the weighting and checkpoint selection were all tuned for PDAL retrieval,
  and the Spearman label is PDAL's own training target. A retrieval tuned for the MSE features could close the
  remaining gap.
- **This does not undo H1.** H1 compares PDAL retrieval with persistence and the MSE regression *model*, and
  holds. It does mean the paper should not attribute the gain to PDAL specifically: MSE-feature retrieval is the
  natural extra baseline. This is an open decision for the authors.

## NHC official forecast (OFCL)

Loader: `tc_analogs.ofcl`.
- **Source.** ATCF a-decks from `https://ftp.nhc.noaa.gov/atcf/archive/2023/a{al,ep}NN2023.dat.gz`, cached in
  `data/raw/adeck/` (58 MB). Only the 31 validation storms were fetched.
- **OFCL's ΔI24** is VMAX(τ 24) − VMAX(τ 0), matched to each window by storm and synoptic time.
- **Coverage.** OFCL exists for 547 of the 568 eval windows; all 31 storms and all 40 RI windows are covered.
  - The 10 Dora windows are missing because Dora crossed into the West Pacific, where NHC and CPHC issue no
    forecasts.
  - The other 11 fall before a storm's first advisory or after its last 24 h forecast.

On the 547 matched windows:

| Arm | ΔI24 MAE (kt) | Nowcast / initial-intensity MAE (kt) | 24 h intensity MAE (kt) | RI Brier | RI ROC-AUC |
|---|---|---|---|---|---|
| PDAL, frozen configuration | 10.16 ± 0.23 [8.08, 12.32] | 7.00 [5.64, 8.42] | 11.05 | 0.058 [0.030, 0.087] | **0.898** [0.840, 0.945] |
| MSE + RI head, tuned | 11.39 ± 0.09 [9.47, 13.53] | 9.16 [8.43, 10.00] | 14.41 | 0.062 | 0.890 |
| **NHC OFCL** | **6.95** [5.67, 8.17] | **1.05** [0.81, 1.30] | **7.01** | **0.055** [0.031, 0.081] | 0.740 [0.643, 0.827] |
| Persistence | 13.00 [10.23, 16.00] | – | – | 0.073 | 0.500 |

- **PDAL − OFCL on ΔI24 MAE is +3.21 kt [+2.03, +4.58].** OFCL is clearly better on intensity change.
- **OFCL's tau-0 intensity is within 1 kt of the final best track.** NHC has reconnaissance, microwave and
  surface data at advisory time, and the best track is later built partly from the same analysis. PDAL's 24 h
  intensity starts from its own satellite-only nowcast; that is why its 24 h intensity MAE (11.05) is worse than
  its ΔI24 MAE.
- **OFCL is also a different kind of forecast.** It is issued about 3 h after the synoptic time, by forecasters
  with every guidance model.
- **RI: OFCL is deterministic and conservative.** Read as yes/no (ΔI24 ≥ 30 kt), it has hit rate 0.50 and
  false-alarm ratio 0.33. PDAL's probabilities rank RI windows better (ROC-AUC 0.90 against 0.74, the latter from
  a 0/1 forecast). At its frozen threshold of 0.115 (computed on all 568 eval windows), PDAL's hit rate is 0.70 with a false-alarm ratio of 0.69 (0.71 at the unrounded F1 threshold 0.1149), so
  the two make a different trade-off. The Brier scores are not directly comparable, because OFCL's "probability"
  is 0 or 1.
- **How to frame it (decided 2026-11-12).** OFCL is an upper reference, not a competitor. PDAL is a satellite-only,
  single-sensor analog method, not a replacement for the official forecast. The paper does not claim the RI ROC-AUC
  difference, because OFCL's AUC comes from a binary forecast. The OFCL comparison shows the gap to operational skill and where the analog RI probabilities could add
  information.

**Otis.** Otis (EP182023) is not in the analog dataset: it is in a held-out set reserved for a separate study, and
is excluded at the storm list by design, as is Jova (EP112023).
Its absence from the 2023 results is not a matching gap.

## Resources

- **Queue.** 21 runs in 2.69 h, data loaded in the main process (`TC_ANALOGS_WORKERS=0`).
- **Smoke test.** Peak system RAM 63.5%; the full queue started on its own.
- **Run.** Peak system RAM under 64% (process tree 3.7 GB), GPU 2.76 GB, with no pauses, stops or failures.

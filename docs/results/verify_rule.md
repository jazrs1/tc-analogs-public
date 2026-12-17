# Verification v1 (leave-one-season-out): reading rule

Written and committed **before any verification result was computed**, on 2026-11-13. It uses the 2017–2023
storms only; the 2024–2025 test years are never read (asserted on every storm ID). No exploratory comparisons
beyond the three below.

## Rule comparisons

Each comparison passes only if the paired 95% storm-bootstrap CI of (first − second) lies **entirely below zero**.
The bootstrap uses 1,000 resamples of storms, seed 0, over the held-out windows pooled across the 7
leave-one-season-out folds. There are **3 rule comparisons**, each read on its own, with no multiplicity
correction.

1. **Retrieval vs regression (ΔI24 MAE, kt).** MSE features + kNN − the same MSE network's regression head.
2. **Nowcast (I_t MAE, kt).** PDAL + kNN nowcast − the arm E recipe.
3. **Interval calibration.** |coverage − 0.80| of the analog 80% interval − the same for the quantile SHIPS-IR
   model's 80% interval.
   - Coverage is recomputed inside every bootstrap resample, so the statistic is
     |cov_analog(b) − 0.80| − |cov_quantile(b) − 0.80|.
   - **Not a blind test.** `explore_v1.md` already reported these two coverages on the same pooled LOSO windows:
     0.825 against 0.752, i.e. errors of 0.025 against 0.048. Only the CI and the per-season breakdown are new.

## Folds

For each season S in 2017–2023 (the year in the ATCF ID):
- **Training:** every analog-split storm (train or val list) not in S. **Held out:** the storms of S.
- **Nothing from S** is used for training, stopping, standardization or the database.

**Models, 1 seed (0) per fold:**
- **PDAL encoder:** reused from env v2 (`data/exports/env_v2/enc_S`). These are the frozen configuration trained on
  the fold's training seasons for a fixed 12 epochs, with every window's embedding already saved. Nothing is
  retrained.
- **MSE regression network:** the frozen MSE baseline (`v2.RegressionRI`, the pinned `mse_baseline` recipe).
  - lr 3e-4, AdamW, storm-capped batches, the same augmentation, 1 warmup epoch, then cosine to zero at epoch
    40, bf16.
  - Trained on the fold's training windows for a **fixed 21 epochs**, keeping the epoch-21 weights. 21 is the
    median best epoch of the three pinned seeds (21, 26, 13), fixed now. The pinned runs selected their
    checkpoint on 2023, which a fold cannot do.
  - Label standardization uses the fold's training windows.
- **Arm E:** the hurricane-intensity recipe as in `v2b.train_e`.
  - ResNet-18 on the single frame t, L1, Adam lr 1e-4, batch 32, fp32.
  - Epoch budget `epochs_for(fold training windows, 6,560 steps, batch 32)`.
  - **The final-epoch weights are kept.** The recipe's first-strict-minimum selection used 2023 validation,
    which a fold cannot use.

**Retrieval** (the frozen retrieval, `configs/final_config.yaml`):
- k = 50 nearest neighbours, inverse-distance weights 1/(d + 1e-6), one window per storm;
- the database is the fold's training-season windows (all filtered windows), as `v2b_report.neighbours`;
- **MSE features:** the 256-d penultimate ReLU output of the head, L2-normalized (as `v3_mse_knn`);
- **PDAL:** the saved fold embeddings, used as the frozen PDAL arm uses them.

**Windows.**
- **Comparisons 1 and 2:** every held-out eval-eligible window (t and t+24 h both synoptic best-track fixes;
  the dataset's `eval_eligible` flag), for example 568 in 2023.
- **Comparison 3:** env v2's pooled held-out windows (3,062), the rows with complete SHIPS IR predictors.
  - **Analog interval:** the weighted empirical q0.10–q0.90 of the 50 environment-re-ranked analogs' ΔI24
    (k = 50, w = 0.25, each fold's seed-0 encoder), exactly as `explore_v1` part a, LOSO setting.
  - **Quantile interval:** q0.10 and q0.90 from the 19-level quantile HistGradientBoosting fits on SHIPS-IR
    inputs, with each fold's wider-grid SHIPS-IR hyperparameters, sorted per window (`explore_v1` part a).

## Reported

- Each rule comparison: pooled point, CI and verdict.
- **Pooled table:**
  - ΔI24 MAE for MSE + kNN and the MSE head;
  - nowcast MAE for PDAL + kNN and arm E;
  - 80% coverage and |coverage − 0.80| for both interval methods;
  - each with its own CI.
- **Per season:** n, both arms, the difference with a within-season storm-bootstrap CI (descriptive), and
  **seasons won** out of 7 (the first arm's point value lower).
- **"Driven by 2023?"** (descriptive, for each comparison). The same pooled difference and CI over the six folds
  2017–2022. A result is called **2023-driven** if it passes pooled but the six-fold point estimate has the
  opposite sign, or its six-fold CI includes zero.
  - Reason: 2023 is the season every frozen configuration was chosen on.
- Training time, epochs, and peak system RAM and GPU (from the queue monitor) for every fold model, plus every
  pause.

## Implementation gates (fold 2023 first; if any gate fails, stop before the other folds)

Fold 2023 trains on exactly the original train split.
1. **Hard gate.** The held-out eval windows are the 568 eval-eligible 2023 windows.
2. **Loop checks.**
   - The MSE network's per-epoch train loss through epoch 21 is within 5% of `pdal_v2b/mse_lr3e-4_s0/log.csv`.
   - Arm E's per-epoch train loss is within 5% of `pdal_v2b/E_s0/log.csv` over its whole budget.
3. **Sanity bands** (1 seed, unselected final epochs, so not exact):
   - the MSE head's ΔI24 MAE on the 568 within ±1.0 kt of the pinned `mse_lr3e-4_s0` head on the same windows;
   - arm E's nowcast MAE within ±1.0 kt of the pinned `E_s0` stored validation predictions on the same windows;
   - PDAL + kNN nowcast from `enc_2023` within ±1.0 kt of the pinned PDAL seed-0 kNN nowcast.

**Comparison count:** 3 rule comparisons; every other CI is descriptive and counted in the report.

## Amendment 1 (2026-11-14, by the user's decision, written before anything below was run)

**What happened.** The fold-2023 loop gate (gate 2) failed on the first run, at the daytime setting of 0 data-loader
workers:
- the MSE network's maximum per-epoch train-loss deviation was 9.2%, and arm E's 13.8%, against the 5% limit;
- gates 1 and 3 passed;
- the other six folds were not run.

**Diagnosis** (`verify_v1.md`):
- the pinned runs' own seeds deviate from seed 0 by up to 18.9% (MSE, s1) and 18.5% (arm E, s2);
- the likely cause is the random stream at 0 workers, while the pinned runs used 2.

**Procedure from here, decided by the user:**
1. **Rerun fold 2023 alone with 2 data-loader workers**, at night settings: the normal 88% RAM stop, no daytime
   limits.
   - The failed 0-worker fold-2023 outputs are moved aside (`f2023_w0_gatefail`), not deleted, and not used.
   - If both loss deviations are within 5%, gate 2 passes as written, and the remaining six seasons (2017–2022) run
     with 2 workers.
2. **If either deviation is still above 5%,** the loss-check threshold becomes the pinned seeds' own spread:
   18.9% for MSE and 18.5% for arm E. This is justified by the seed-to-seed comparison above. 2017–2022 then run,
   with 2 workers.

**What stays the same:**
- Gates 1 and 3 and their tolerances are unchanged, and must pass on the rerun.
- The 2-worker fold-2023 run is the one used in every result.
- Everything else in this rule is unchanged: comparisons, pass criteria, folds, windows and reporting.

## Amendment 2 (2026-11-14, by the user's decision (d), written before anything below was run)

**What happened.** The amendment-1 rerun of fold 2023 at 2 data-loader workers passed gate 1 and amendment 1 step
2's gate 2 (MSE 7.7% ≤ 18.9%, arm E 16.4% ≤ 18.5%), but failed gate 3's MSE band: the head's ΔI24 MAE was 13.34 kt
against the pinned 11.59 ± 1.0 kt. The pinned runs were selected on 2023; the fold run keeps unselected epoch-21
weights, so the ±1.0 kt band around a selected run does not measure the run-to-run spread of unselected runs.

**Procedure from here, decided by the user:**
1. **Three extra fold-2023 seeds** (seeds 1, 2, 3) of the MSE regression network and of arm E, trained exactly as
   the fold models (same code, fold-2023 training storms, MSE fixed 21 epochs with epoch-21 weights kept, arm E its
   full budget with final weights kept). They are written to `f2023_seeds/{mse,E}_s{1,2,3}/`; nothing in `f2023/`
   is overwritten.
2. **New gate-3 bands** on the 568 eval-eligible 2023 windows:
   - MSE head ΔI24 MAE: [min of the 3 seeds − 1.0, max of the 3 seeds + 1.0] kt;
   - arm E nowcast MAE: [min of the 3 seeds − 1.0, max of the 3 seeds + 1.0] kt;
   - PDAL kNN nowcast: unchanged (± 1.0 kt of the pinned value), because nothing is retrained there.
3. **The run judged is the 2-worker fold-2023 run** already in `f2023/` (amendment 1). The earlier 0-worker run
   (`f2023_w0_gatefail`) is not used for any gate or verdict, and is not one of the 3 seeds.
4. Gate 1 is unchanged. Gate 2 uses amendment 1 step 2's thresholds (18.9% MSE, 18.5% arm E).
5. **If the 2-worker run falls inside both new bands** (and gates 1 and 2 pass), the remaining six seasons
   2017–2022 run, then the report, with every comparison, criterion and reporting item as written above.
   **If not, verification closes as untested**: no other fold is run, and all three rule comparisons are reported
   as untested under leave-one-season-out.

**Settings.** The user's current daytime settings apply to everything trained under this amendment: 0 data-loader
workers, BelowNormal priority, an 80% RAM stop with resume after 2 minutes below 70%, and a PAUSE file at
`data/exports/verify_v1/PAUSE`. So the 3 seeds and folds 2017–2022 run at 0 workers, while the judged fold-2023 run
used 2 (amendment 1). The worker count changes only the random stream, not the recipe.

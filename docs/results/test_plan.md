# Test plan: the single 2024–2025 test run ("Path A": retrieval vs regression)

Written 2026-11-15, before the test split has been read. It fixes exactly what the one test run computes and which
results count as test claims. The run is `tc_analogs.final_run` (`docs/review/README.md` section 8). The
configuration is `configs/final_config.yaml`; its pinned values from 2026-11-12 are unchanged, and this plan adds
the `checkpoints.arm_e` and `ships_baselines` entries.

## The one command

```
.venv\Scripts\python.exe -m tc_analogs.final_run --split test --final-test-run
```

It writes `data/exports/final_test/results.json` and `tables.md`. The `decisions` block of `results.json` and the
"Decisions" table in `tables.md` hold the two verdicts.

## Rule comparisons (the only test claims)

Both comparisons use the eval-eligible test windows: t and t+24 h are both best-track fixes, under the frozen
filters (land at t and t+24 h, TS/HU at the anchor t).

**Statistic.** The difference is MAE(first) − MAE(second), in kt.
- Each arm's MAE is the mean over its 3 pinned seeds of the per-seed MAE, the same aggregation `final_run` uses
  for every multi-seed arm (`v2b_report.arm_table`).
- Single-seed comparisons are not used.

**CI.** Paired 95% storm bootstrap: 1,000 resamples of whole storms with replacement, seed 0
(`v2b_metrics.storm_bootstrap`), percentile interval.
- The same resamples serve both arms.
- The seed mean is taken inside every resample.

**Pass.** The whole 95% CI lies below zero. A CI that touches or crosses zero is a fail.

| # | Comparison (first − second) | Metric | Arms |
|---|---|---|---|
| Primary | MSE features + kNN − the same pinned MSE network's regression head | ΔI24 MAE (kt) | `mse_knn` vs `mse` |
| Secondary | PDAL + kNN − arm E | nowcast I_t MAE (kt) | `pdal` vs `arm_e` |

### Primary arms

- **MSE features + kNN.** The pinned `mse_lr3e-4_s{0,1,2}` networks provide the 256-d penultimate head features,
  L2-normalized (`v3_mse_knn.Penultimate`).
  - Retrieval is the frozen one: k = 50, weights 1/(d + 10⁻⁶), one window per storm, train-split database.
  - The train database features are `<exports>/pdal_v3/mse_knn/features_s{0,1,2}.npz`.
  - The ΔI24 forecast is the weighted mean of the neighbours' ΔI24.
- **MSE regression head.** The same 3 networks' direct ΔI24 output, de-standardized with the train-split mean and SD.

### Secondary arms

- **PDAL + kNN.** The pinned `pdal_lr1e-4_s{0,1,2}` encoders, the same retrieval, and the train embeddings stored
  with each checkpoint. The nowcast is the weighted mean of the neighbours' I_t.
- **Arm E.** The intensity-estimation recipe (`v2b.train_e`): ResNet-18 on the single frame t, L1 loss.
  - Checkpoints are the pinned `E_s{0,1,2}/best.pt`, the first strict minimum of validation MAE.
  - These are the weights whose stored `val_pred` gave every reported arm E validation number: 6.99 kt for `E_s0`
    and 6.9 kt over 3 seeds, on the 568 windows.
  - Inference is fp32 with `v2b.predict_kt`, batch 128, as the stored predictions were made.
- **Pre-committed and reported regardless of outcome** (decided 2026-11-15, after the validation dry run below showed
  it would not pass on 2023). The secondary comparison stays in the plan unchanged, and its test result, pass or
  fail, is reported in full alongside the primary.

### Multiplicity

There are **2 rule comparisons**. Each is read on its own, with no correction, and the paper states that two were
made.

No other number from the test run is a test claim. Everything else is reported with CIs as description only:
- every other arm and paired difference;
- the RI contingency at the fixed threshold 0.115;
- H3 calibration;
- the operational and sensitivity rows;
- the SHIPS-IR baselines and OFCL.

These comparisons are the same two that leave-one-season-out verification tested on 2017–2023 (`verify_v1.md`,
comparisons 1–2, both PASS). Interval calibration, comparison 3, failed there and is not tested here.

## Reported baselines (no pass rule)

- **Persistence.** ΔI24 = 0.
- **SHIPS-IR GBT and SHIPS-IR + analogs GBT,** frozen as in env v1 (`env_v1_rule.md`, `env_analogs_v1.md`).
  - **Inputs.** The 6 SHIPS environment predictors at t (SHDC, DSST, COHC, RHMD, VMPI, VMPI − VMAX), best-track
    I_t, the 12 h change I_t − I_{t−12 h}, and the 16 SHIPS IR00 items 2–17.
    - "+ analogs" adds the PDAL-rr analog products (env v1's primary combined arm): analog ΔI24, P(RI), I_t and the
      mean image distance.
    - The analogs are environment-re-ranked PDAL, k = 50, w = 0.25, one fit per pinned PDAL seed.
    - Training windows get leave-storm-out products; queries retrieve from the train database.
  - **Fitted configuration.** The env v1 GBTs were not saved, so the run refits them deterministically.
    - Models: sklearn `HistGradientBoostingRegressor` for ΔI24 and `HistGradientBoostingClassifier` for
      ΔI24 ≥ 30 kt.
    - Hyperparameters and `random_state` are pinned in `final_config.yaml` `ships_baselines`. They are the values
      env v1's grouped-by-storm 5-fold CV chose on train (`<exports>/env_v1/results.json` `params`): seed 0 for
      SHIPS-IR, seed s for the PDAL seed-s combined fit.
    - No grid search runs at test time.
  - **Training data: the train split, 2017–2022.** These are env v1's 2,535 train rows with complete predictors.
    Why not 2017–2023:
    - This is the only configuration that was validated. The CV chose its hyperparameters on these rows, and the
      dry run reproduces env v1's numbers exactly (table below).
    - It matches the main retrieval row, whose database is also train-only.
    - Refitting on 2017–2023 would be a new, unvalidated model.
  - **Test windows.** Eval-eligible test windows with complete environment, SHIPS IR and 12 h history.
    - Values are matched by exact synoptic time; nothing is imputed or interpolated.
    - The count and the drops (no environment, missing IR only, no 12 h history) are reported.
    - The 2024–2025 SHIPS cases are read only through `environment.load_test(final_test_run=True)`, called only in
      test mode. `environment.load` refuses the test years.
    - **Coverage.** `ships_coverage.json` shows SHDC, DSST, COHC, RHMD, VMPI and VMAX 100% present for 2024–2025
      (NOHC, which is not used, is partial or absent). It does not cover the IR00 record, so test-year IR coverage
      is unknown until the run. If no test window has complete predictors, the SHIPS baselines are reported as
      unavailable (n = 0) and the run continues; the rule comparisons do not depend on them.
- **NHC OFCL (reference).** ATCF a-deck OFCL, ΔI24 = VMAX(τ 24) − VMAX(τ 0), on the eval windows with a matched
  forecast (storm and synoptic time).
  - Shown alongside PDAL, the MSE head and persistence on the same matched windows.
  - The preflight downloads missing test a-decks before anything is evaluated.

## Checkpoints (under `data/exports/pdal_v2b/`, hash-checked in preflight)

| Arm | Path | SHA-256 |
|---|---|---|
| PDAL s0 | `pdal_lr1e-4_s0/best.pt` | `1be3d439208052be03f5228cb812aef7bdf2d068b4f3a42d2283a00b5d6342b1` |
| PDAL s1 | `pdal_lr1e-4_s1/best.pt` | `563ec5b96314007ec9434e79a883615c226ef2842e88e1c6ba5039f9ac763dfc` |
| PDAL s2 | `pdal_lr1e-4_s2/best.pt` | `4c742eaa640d6c1a88a19fa1689534b8a684702c56c4eef24e986bf76b209e32` |
| MSE s0 | `mse_lr3e-4_s0/best.pt` | `7d00c8b071d5a993b88c166e32dab0c394a3629e0716dd52faf094dc1b4a172f` |
| MSE s1 | `mse_lr3e-4_s1/best.pt` | `b524ac9f8787c4dd1e0a0961dfe875c20f3030b374714952e9997265d3650718` |
| MSE s2 | `mse_lr3e-4_s2/best.pt` | `5d918f80ed6887a3960c9470fa51cc20f53df0eb7606a7c12a61f5691b1fe3a0` |
| Arm E s0 | `E_s0/best.pt` | `d6a0aa79741d3e01c895aae296e077d3df04f024be8e2293858c3a9d576f8779` |
| Arm E s1 | `E_s1/best.pt` | `7f985303710ab4c9503716d7addd0af1d97e9a8a3d8dd3b8cb622ba93c9a09a7` |
| Arm E s2 | `E_s2/best.pt` | `a64a9dcfcbf6d818d9f8555dc4ce41a63b86b10ffb4ea2463e837641ec7a87d7` |

## What the run refuses

- **`--split test` without `--final-test-run`.** It exits before any test ID is read (`tests/test_final_run.py`).
- **A second test run.** If `data/exports/final_test/results.json` exists, preflight stops. `results.json` is written
  once, at the very end, so a crash part-way leaves no results and the run can be repeated.
- **A checkpoint that is missing or fails its SHA-256 check,** for any of the 9 above (`tests/test_final_extras.py`).
- **Missing inputs.** A missing MSE-feature train database or missing SHIPS files.
- **A missing test a-deck** that cannot be downloaded.

## Dry run on validation (2026-11-15)

The same command without flags (`--split val`) rehearses everything on the 2023 validation storms and checks it
against the reported numbers.
- **Output:** `data/exports/final_val/`, which overwrote the 2026-11-12 rehearsal. The old copy is kept in
  `data/exports/final_val_2026-11-12/`.
- **Result:** rehearsal **PASS**. Every earlier check still matches.

New checks:

| Quantity (validation) | Reported | Reproduced |
|---|---|---|
| Primary: MSE features + kNN − MSE head, ΔI24 MAE | −1.118 [−1.683, −0.611] (`pdal_v3/mse_knn/results.json`) | −1.118 [−1.683, −0.611] |
| Arm E nowcast MAE, s0 / s1 / s2 (568 windows) | 6.99 / 6.77 / 6.95 (stored `val_pred`) | 6.99 / 6.77 / 6.95; max \|pred − stored\| = 0 |
| Arm E nowcast MAE, 3-seed mean | 6.9 (`pdal_v1.md`) | 6.90 |
| SHIPS-IR set | 546 windows | 546 |
| Persistence on the SHIPS-IR set | 12.87 | 12.87 |
| SHIPS-IR GBT: ΔI24 MAE / Brier / AUC | 9.72 / 0.0472 / 0.887 | 9.72 / 0.0472 / 0.887 (differences 0) |
| SHIPS-IR + analogs: ΔI24 MAE / Brier / AUC | 9.37 / 0.0476 / 0.905 | 9.37 / 0.0476 / 0.905 (differences ≤ 7 × 10⁻¹⁸) |
| 12 h history | `env_v0/hist12.npz` | identical |

**Tolerances.** 0.05 kt for kt quantities, and 0.002 for probabilities and AUC. Arm E must also match the reported
6.99 and 6.9 at their printed precision. All reproduced values are exact.

**The secondary comparison on validation is new.** No earlier report used the pinned k = 50 PDAL arm against arm E:
- PDAL + kNN 7.19 kt, against arm E's 6.90 kt;
- difference **+0.29 [−0.37, +1.03]**, so it would not pass on 2023.

It was computed here for the first time and changes nothing in this plan. It is recorded so that the test verdict
can be read against it:
- out of season the comparison passed narrowly, −0.68 [−1.20, −0.18], with fold models and 3 of 7 seasons won;
- on 2023, with the pinned models, arm E is ahead on the point estimate.

## Label-free pre-flight (run 2026-11-15)

`.venv\Scripts\python.exe -m tc_analogs.final_run --preflight` checks the test INPUTS and reads no label
(`tc_analogs/final_preflight.py`; `tests/test_final_preflight.py` fails if a label column, HURDAT2 or SHIPS VMAX is
read). Frame windows are built from the storm CSVs' time / is_fix / lat / lon / status columns only; SHIPS is read at
lead 0 without VMAX (the current intensity, the nowcast label), so `pot` is not checked; a-decks are downloaded, not
parsed. No metric is computed. Output: `<exports>/final_test_preflight/` (not `final_test/`).

| Item | Count |
|---|---|
| Test storms | 49 (none in the spent-2025 list) |
| Candidate windows (all frames present) | 1,771 |
| Removed: over land at t or t + 24 h / not TS or HU at t | 189 / 277 |
| Kept windows (frozen filters) | 1,305, from 43 storms |
| Eval-eligible (best-track fix flag at t and t + 24 h) | 530 |
| Kept windows with a synoptic anchor | 534 |
| … of which complete lead-0 SHIPS (shear, SST, OHC, RH, MPI, IR00) | 532 |
| Kept windows with a non-finite input frame | 0 |
| a-decks present | 49 of 49 |

Missing data per storm:
- no kept window (all filtered out): AL012024, AL022025, AL032024, AL152024, AL172024, EP112024;
- one synoptic window without complete SHIPS: EP102024 (7 of 8), EP132025 (10 of 11).

## Not produced by the command

- The test versions of Figs. 2–4 (a separate re-plot step, not written yet).
- Table 2's ρ column.

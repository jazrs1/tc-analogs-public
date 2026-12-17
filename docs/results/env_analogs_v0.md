# Environment-aware analogs, version 0: SHIPS environment and analog re-ranking (validation only)

**Branch `feature/env-analogs`, 2026-11-12.**
- No image network was trained or retrained, and nothing was read from the 2024–2025 test years: the SHIPS parser
  refuses them by default.
- Code: `tc_analogs.environment` (parser), `tc_analogs.env_v0` (analysis) and `tc_analogs.env_v0_report` (tables).
- Reading rule: `env_v0_rule.md`, committed before any result was read.
- Scope and coverage: `env_analogs_scope.md` (on `feature/v2`).

## Data and leakage handling

- **Source.** The SHIPS developmental database (CIRA, 7-day files, 1982–2025), parsed for 2017–2023 only.
- **Predictors** (field names in the scope doc):
  - 850–200 hPa shear: SHDC;
  - SST: DSST;
  - ocean heat content: COHC, climatological, because real-time NOHC is missing for 2025; NOHC was run as a
    coverage check;
  - 700–500 hPa RH: RHMD;
  - potential intensity: VMPI;
  - potential minus current intensity: VMPI − VMAX.
- **Leakage rule.**
  - Only the t = 0 column is ever read. Every value goes through one reader that refuses any other lead.
  - Tests in `tests/test_environment.py`:
    - non-zero leads raise;
    - a spy confirms the reader is only ever called with lead 0;
    - a synthetic file whose future columns hold a sentinel never yields that sentinel.
- **Matching** is by storm ID and exact synoptic time, with no interpolation. Missing values stay NaN, and the
  window is dropped from the environment arms only. Nothing is imputed.

## Coverage

- **Eval-eligible windows are almost all complete.**
  - Train: 100% in every basin and year.
  - Validation: 100% Atlantic, 96% East Pacific.
- **All training windows are only about half complete** (31–51% per basin and year), because windows anchored at
  03, 09, 15 and 21 UTC have no SHIPS case.
- **Real-time NOHC** gives the same complete shares on these years (2017–2023). Its gap is in 2024–2025.

**Evaluation set.** Every arm below is scored on the same 548 of the 568 validation eval windows (31 storms, 37 of
40 RI). 20 windows are dropped:
- 11 have no SHIPS case at their time;
- 9 have no best-track intensity 12 h before t (the "last 12 h change" predictor);
- 0 have a missing predictor.

**Subgroups.** Intensifying (ΔI24 > 5 kt): 155. Storm age < 48 h: 120. RI: 37.

The environment-only models train on 2,544 train windows: synoptic anchors with complete predictors and 12 h
history.

## Environment-only baseline ("SHIPS-lite") against the analogs, same 548 windows

The inputs are the 6 predictors, the best-track current intensity and the best-track change over the last 12 h.
- **env_lin:** linear regression for ΔI24, plus logistic regression for RI.
- **env_gbt:** gradient-boosted trees (scikit-learn HistGradientBoosting: 300 iterations, learning rate 0.05,
  not tuned).

| Arm | ΔI24 MAE, all | Intensifying | Storm age < 48 h | RI cases | RI Brier | ROC-AUC |
|---|---|---|---|---|---|---|
| PDAL + kNN (current, w = 0) | 10.02 [7.99, 12.08] | 15.17 [11.79, 18.55] | 12.13 [8.52, 16.23] | 32.2 [27.3, 36.1] | 0.0530 [0.0273, 0.0817] | 0.903 [0.848, 0.951] |
| MSE features + kNN (w = 0) | 10.21 [8.14, 12.35] | 14.86 [11.72, 18.00] | 11.60 [8.01, 15.56] | 30.2 [25.1, 34.2] | 0.0538 [0.0287, 0.0835] | 0.872 [0.809, 0.931] |
| env_lin | 10.63 [8.94, 12.34] | 14.36 [10.74, 17.82] | 11.83 [7.86, 16.01] | 34.4 [29.6, 38.3] | 0.0550 [0.0307, 0.0800] | 0.848 [0.762, 0.923] |
| env_gbt | 10.24 [8.47, 12.29] | 15.40 [12.31, 18.68] | 12.21 [8.69, 16.07] | 29.6 [24.5, 34.3] | 0.0534 [0.0266, 0.0835] | 0.875 [0.795, 0.944] |
| Persistence | 12.85 [10.14, 15.73] | 21.87 [17.68, 26.03] | 16.92 [10.87, 23.23] | 44.6 [39.6, 49.6] | 0.0675 | 0.500 |

**Environment alone is about as good as the image analogs.** env_gbt − PDAL is +0.22 kt. The environment models
also get the best-track current intensity and 12 h trend, which the image arms must infer, so this comparison
favours them.

## Design (a): re-rank image analogs by environment

**Method.**
- Candidates: the top 200 train windows by image distance, extended until they hold k distinct storms.
- Ranking: d_img + w × d_env, where d_env is the Euclidean distance between predictor vectors standardized with
  train statistics. The nearest window per storm is kept, the top k are used, and weights are inverse distance.
- w = 0 reproduces the current products exactly on real data (max |ΔI24| difference 0.0 for both embeddings),
  checked by a unit test and in the run.
- w > 0 can only use train windows with complete predictors. The "w = 0, env-complete database" row isolates that
  database change.

**Primary cell under the rule:** PDAL, k = 50. Its best w > 0 is 0.25, which has the lowest overall MAE. All
differences below are w = 0.25 minus the reference, in kt (Brier unitless), with paired 95% storm-bootstrap CIs.

| Metric | w = 0.25 | − w = 0 (current) | − w = 0, env-complete database | − env_gbt | − env_lin |
|---|---|---|---|---|---|
| ΔI24 MAE, all | 9.68 | **−0.34 [−0.56, −0.15]** | **[−0.63, −0.17]** | [−1.29, +0.35] | **[−1.86, −0.04]** |
| Intensifying | 14.46 | **−0.71 [−1.08, −0.31]** | **[−1.81, −0.75]** | [−2.14, +0.37] | [−1.11, +1.47] |
| Storm age < 48 h | 11.34 | **−0.79 [−1.16, −0.43]** | **[−1.41, −0.47]** | [−2.11, +0.43] | [−1.60, +0.60] |
| RI cases | 30.4 | **−1.81 [−2.30, −1.29]** | **[−3.27, −1.92]** | [−2.26, +3.33] | **[−6.40, −1.89]** |
| RI Brier | 0.0493 | **−0.0037 [−0.0076, −0.0003]** | **[−0.0065, −0.0012]** | [−0.0116, +0.0038] | [−0.0140, +0.0045] |
| ROC-AUC | 0.904 | +0.000 [−0.032, +0.027] | [−0.017, +0.028] | [−0.032, +0.104] | **[+0.009, +0.125]** |

**Checks on the primary cell.**
- **Without pot (5 predictors, w = 0.25).** The gain remains: ΔI24 MAE 9.75, against w = 0 [−0.49, −0.07] and
  against the env-complete database [−0.59, −0.09].
  - It stays on the subgroups: intensifying [−0.91, −0.14], RI [−1.92, −1.13].
  - So it is not mainly the current-intensity information in pot.
- **Image-distance weights** (re-rank by the combined distance, weight by image distance): about the same, 9.73
  [−0.49, −0.13] against w = 0.
- **MSE features, k = 50, w = 0.25:** a similar gain of [−0.54, −0.16] against w = 0 (9.88 kt).
- **k = 20:** similar gains (full grid below).
- **The gain does not depend on w.** All w from 0.25 to 2 give 9.68–9.74 kt. At w = 0.25 the environment distance
  already dominates the ranking within the image shortlist. Design (a) therefore works as "an image shortlist of
  about 200 windows, re-ordered by environment", and w is not resolved by these data.

## Verdict (rule in `env_v0_rule.md`)

- **Environment helps the analogs beyond noise, by a modest amount on average and more where it matters.**
  Re-ranking PDAL analogs by environment (w = 0.25, k = 50):
  - lowers ΔI24 MAE by 0.34 kt [0.15, 0.56];
  - lowers it by 0.71 kt on intensifying windows, 0.79 kt on storms younger than 48 h, and 1.8 kt on RI cases;
  - improves the RI Brier score;
  - leaves ROC-AUC unchanged.

  All the MAE and Brier CIs exclude zero against both the current analogs and the env-complete database. The gain
  survives removing the current-intensity predictor.
- **It does not beat the environment-only baseline beyond noise.** It beats the linear one (−0.95 kt overall, CI
  [−1.86, −0.04]) but not the gradient-boosted one (−0.56 kt, CI [−1.29, +0.35]).
- **Shrinkage remains.** The RI-case error stays near 30 kt.
- **Caveats.**
  - w was selected from 4 values on the same 31 storms, so the selected cell's CIs are somewhat optimistic. The
    flat response across w makes the selection effect small here.
  - The SHIPS t = 0 values come from analyses at the best-track position, which is slightly more than an
    operational forecaster has at t.
  - The environment-only models use best-track I_t and the 12 h trend.
  - Everything is validation-only. Nothing here has touched the frozen configuration or the test split.

## Full tables

Generated by `python -m tc_analogs.env_v0_report` from `<exports>/env_v0/results.json`.

## Coverage (COHC set)

| Split | Basin | Year | Windows | Complete (all windows) | Eval windows | Complete (eval) |
|---|---|---|---|---|---|---|
| train | AL | 2017 | 509 | 49% | 241 | 100% |
| train | AL | 2018 | 557 | 43% | 233 | 100% |
| train | AL | 2019 | 568 | 36% | 203 | 100% |
| train | AL | 2020 | 854 | 36% | 303 | 100% |
| train | AL | 2021 | 680 | 31% | 210 | 100% |
| train | AL | 2022 | 560 | 33% | 186 | 100% |
| train | EP | 2017 | 401 | 50% | 201 | 100% |
| train | EP | 2018 | 549 | 50% | 276 | 100% |
| train | EP | 2019 | 243 | 49% | 119 | 100% |
| train | EP | 2020 | 348 | 51% | 176 | 100% |
| train | EP | 2021 | 338 | 51% | 171 | 100% |
| train | EP | 2022 | 484 | 51% | 247 | 100% |
| val | AL | 2023 | 941 | 34% | 321 | 100% |
| val | EP | 2023 | 490 | 48% | 247 | 96% |

NOHC instead of COHC, complete share of eval windows: train AL 2017 100%, train AL 2018 100%, train AL 2019 100%, train AL 2020 100%, train AL 2021 100%, train AL 2022 100%, train EP 2017 100%, train EP 2018 100%, train EP 2019 100%, train EP 2020 100%, train EP 2021 100%, train EP 2022 100%, val AL 2023 100%, val EP 2023 96%

## Evaluation windows

```
{
 "eval": 568,
 "complete": 548,
 "train_rows": 2544,
 "dropped_no_ships_case": 11,
 "dropped_missing_predictor": 0,
 "dropped_no_12h_history": 9,
 "dropped_storms": [
  "AL132023",
  "AL142023",
  "AL182023",
  "AL192023",
  "AL202023",
  "EP012023",
  "EP052023",
  "EP082023",
  "EP092023",
  "EP152023"
 ],
 "ri_kept": 37,
 "ri_eval": 40
}
{"all": 548, "intensifying": 155, "young": 120, "ri": 37}
```

## Baselines on the same windows

| Arm | ΔI24 MAE, all | intensifying | < 48 h | RI cases | RI Brier | ROC-AUC |
|---|---|---|---|---|---|---|
| PDAL + kNN (w = 0) | 10.02 [7.99, 12.08] | 15.17 [11.79, 18.55] | 12.13 [8.52, 16.23] | 32.18 [27.29, 36.07] | 0.0530 [0.0273, 0.0817] | 0.903 [0.848, 0.951] |
| MSE features + kNN (w = 0) | 10.21 [8.14, 12.35] | 14.86 [11.72, 18.00] | 11.60 [8.01, 15.56] | 30.21 [25.07, 34.23] | 0.0538 [0.0287, 0.0835] | 0.872 [0.809, 0.931] |
| env_lin | 10.63 [8.94, 12.34] | 14.36 [10.74, 17.82] | 11.83 [7.86, 16.01] | 34.38 [29.55, 38.33] | 0.0550 [0.0307, 0.0800] | 0.848 [0.762, 0.923] |
| env_gbt | 10.24 [8.47, 12.29] | 15.40 [12.31, 18.68] | 12.21 [8.69, 16.07] | 29.55 [24.46, 34.25] | 0.0534 [0.0266, 0.0835] | 0.875 [0.795, 0.944] |
| persistence | 12.85 [10.14, 15.73] | 21.87 [17.68, 26.03] | 16.92 [10.87, 23.23] | 44.59 [39.56, 49.55] | 0.0675 [0.0321, 0.1061] | 0.500 [0.500, 0.500] |

## Re-ranking grid

Point values; differences are candidate − reference, ΔI24 MAE (kt), paired 95% storm-bootstrap CI.

| Embedding | k | w | Predictors | Weights | ΔI24 MAE | Intensifying | < 48 h | RI cases | Brier | AUC | − w = 0 (all) | − w = 0 (intensifying) | − w = 0 (RI) | − w = 0 env-db (all) | − env_lin (all) | − env_gbt (all) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pdal | 20 | 0.0 | env6 | combined | 10.04 | 14.68 | 11.87 | 31.3 | 0.0543 | 0.870 | [+0.00, +0.00] | [+0.00, +0.00] | [+0.00, +0.00] | [-0.22, +0.06] | [-1.61, +0.44] | [-1.00, +0.84] |
| pdal | 20 | 0.25 | env6 | combined | 9.64 | 14.14 | 11.09 | 28.5 | 0.0478 | 0.895 | [-0.75, -0.10] | [-1.21, +0.13] | [-4.23, -1.13] | [-0.83, -0.18] | [-1.93, +0.00] | [-1.26, +0.24] |
| pdal | 20 | 0.5 | env6 | combined | 9.67 | 14.07 | 11.13 | 28.4 | 0.0473 | 0.893 | [-0.73, -0.07] | [-1.31, +0.10] | [-4.32, -1.31] | [-0.80, -0.15] | [-1.93, +0.02] | [-1.25, +0.26] |
| pdal | 20 | 1.0 | env6 | combined | 9.68 | 14.12 | 11.13 | 28.5 | 0.0475 | 0.892 | [-0.74, -0.04] | [-1.27, +0.15] | [-4.19, -1.17] | [-0.81, -0.13] | [-1.92, +0.02] | [-1.22, +0.26] |
| pdal | 20 | 2.0 | env6 | combined | 9.70 | 14.14 | 11.11 | 28.6 | 0.0473 | 0.894 | [-0.73, -0.01] | [-1.22, +0.17] | [-4.13, -1.02] | [-0.80, -0.11] | [-1.92, +0.04] | [-1.20, +0.27] |
| pdal | 20 | w0_envdb | env6 | combined | 10.13 | 15.26 | 12.10 | 31.9 | 0.0540 | 0.856 | [-0.06, +0.22] | [+0.19, +0.93] | [-0.60, +1.58] | [+0.00, +0.00] | [-1.53, +0.50] | [-0.86, +0.82] |
| pdal | 50 | 0.0 | env6 | combined | 10.02 | 15.17 | 12.13 | 32.2 | 0.0530 | 0.903 | [+0.00, +0.00] | [+0.00, +0.00] | [+0.00, +0.00] | [-0.15, +0.05] | [-1.65, +0.38] | [-1.03, +0.81] |
| pdal | 50 | 0.25 | env6 | combined | 9.68 | 14.46 | 11.34 | 30.4 | 0.0493 | 0.904 | [-0.56, -0.15] | [-1.08, -0.31] | [-2.30, -1.29] | [-0.63, -0.17] | [-1.86, -0.04] | [-1.29, +0.35] |
| pdal | 50 | 0.5 | env6 | combined | 9.70 | 14.38 | 11.29 | 30.2 | 0.0489 | 0.906 | [-0.57, -0.11] | [-1.20, -0.37] | [-2.49, -1.45] | [-0.64, -0.13] | [-1.85, -0.04] | [-1.26, +0.34] |
| pdal | 50 | 1.0 | env6 | combined | 9.73 | 14.35 | 11.29 | 30.2 | 0.0487 | 0.905 | [-0.57, -0.07] | [-1.25, -0.38] | [-2.59, -1.37] | [-0.65, -0.08] | [-1.81, -0.04] | [-1.23, +0.37] |
| pdal | 50 | 2.0 | env6 | combined | 9.74 | 14.34 | 11.29 | 30.2 | 0.0488 | 0.905 | [-0.57, -0.03] | [-1.27, -0.38] | [-2.62, -1.36] | [-0.65, -0.05] | [-1.79, -0.03] | [-1.22, +0.39] |
| pdal | 50 | w0_envdb | env6 | combined | 10.07 | 15.76 | 12.28 | 33.0 | 0.0531 | 0.898 | [-0.05, +0.15] | [+0.37, +0.80] | [+0.25, +1.21] | [+0.00, +0.00] | [-1.63, +0.47] | [-0.99, +0.84] |
| mse_features | 20 | 0.0 | env6 | combined | 10.34 | 14.62 | 11.55 | 29.7 | 0.0559 | 0.822 | [+0.00, +0.00] | [+0.00, +0.00] | [+0.00, +0.00] | [-0.18, +0.06] | [-1.17, +0.71] | [-0.66, +1.11] |
| mse_features | 20 | 0.25 | env6 | combined | 9.96 | 14.21 | 10.85 | 26.3 | 0.0523 | 0.852 | [-0.68, -0.12] | [-1.21, +0.34] | [-4.48, -2.23] | [-0.73, -0.19] | [-1.59, +0.28] | [-1.01, +0.64] |
| mse_features | 20 | 0.5 | env6 | combined | 9.97 | 14.26 | 10.79 | 26.7 | 0.0519 | 0.863 | [-0.73, -0.07] | [-1.27, +0.51] | [-4.06, -1.62] | [-0.78, -0.13] | [-1.57, +0.25] | [-0.97, +0.61] |
| mse_features | 20 | 1.0 | env6 | combined | 9.95 | 14.21 | 10.81 | 26.7 | 0.0510 | 0.863 | [-0.77, -0.07] | [-1.36, +0.53] | [-4.05, -1.73] | [-0.83, -0.13] | [-1.58, +0.21] | [-1.02, +0.58] |
| mse_features | 20 | 2.0 | env6 | combined | 9.98 | 14.27 | 10.81 | 26.9 | 0.0509 | 0.862 | [-0.73, -0.05] | [-1.31, +0.59] | [-3.97, -1.50] | [-0.79, -0.11] | [-1.56, +0.25] | [-0.98, +0.60] |
| mse_features | 20 | w0_envdb | env6 | combined | 10.40 | 15.18 | 11.77 | 29.9 | 0.0564 | 0.835 | [-0.06, +0.18] | [+0.40, +0.74] | [-0.28, +0.51] | [+0.00, +0.00] | [-1.16, +0.81] | [-0.62, +1.19] |
| mse_features | 50 | 0.0 | env6 | combined | 10.21 | 14.86 | 11.60 | 30.2 | 0.0538 | 0.872 | [+0.00, +0.00] | [+0.00, +0.00] | [+0.00, +0.00] | [-0.19, +0.02] | [-1.36, +0.58] | [-0.85, +1.03] |
| mse_features | 50 | 0.25 | env6 | combined | 9.88 | 14.36 | 10.74 | 28.4 | 0.0512 | 0.872 | [-0.54, -0.16] | [-0.99, -0.06] | [-2.67, -1.00] | [-0.64, -0.25] | [-1.69, +0.19] | [-1.14, +0.60] |
| mse_features | 50 | 0.5 | env6 | combined | 9.85 | 14.24 | 10.65 | 28.3 | 0.0503 | 0.876 | [-0.59, -0.18] | [-1.15, -0.15] | [-2.86, -1.05] | [-0.71, -0.24] | [-1.71, +0.13] | [-1.18, +0.55] |
| mse_features | 50 | 1.0 | env6 | combined | 9.83 | 14.20 | 10.65 | 28.2 | 0.0498 | 0.879 | [-0.63, -0.19] | [-1.21, -0.16] | [-3.04, -1.08] | [-0.75, -0.25] | [-1.70, +0.09] | [-1.18, +0.52] |
| mse_features | 50 | 2.0 | env6 | combined | 9.84 | 14.19 | 10.63 | 28.2 | 0.0496 | 0.877 | [-0.64, -0.18] | [-1.25, -0.14] | [-3.01, -1.02] | [-0.75, -0.23] | [-1.69, +0.10] | [-1.16, +0.53] |
| mse_features | 50 | w0_envdb | env6 | combined | 10.30 | 15.36 | 11.72 | 30.6 | 0.0548 | 0.847 | [-0.02, +0.19] | [+0.32, +0.68] | [-0.13, +0.84] | [+0.00, +0.00] | [-1.32, +0.68] | [-0.75, +1.12] |
| pdal | 50 | 0.25 | env5_nopot | combined | 9.75 | 14.64 | 11.48 | 30.6 | 0.0494 | 0.908 | [-0.49, -0.07] | [-0.91, -0.14] | [-1.92, -1.13] | [-0.59, -0.09] | [-1.81, +0.02] | [-1.26, +0.47] |
| pdal | 50 | 0.5 | env5_nopot | combined | 9.77 | 14.55 | 11.43 | 30.4 | 0.0488 | 0.910 | [-0.52, -0.02] | [-1.03, -0.20] | [-2.14, -1.26] | [-0.62, -0.04] | [-1.79, +0.04] | [-1.24, +0.49] |
| pdal | 50 | 1.0 | env5_nopot | combined | 9.80 | 14.50 | 11.41 | 30.4 | 0.0488 | 0.910 | [-0.55, +0.05] | [-1.12, -0.20] | [-2.25, -1.26] | [-0.65, +0.02] | [-1.79, +0.06] | [-1.25, +0.51] |
| pdal | 50 | 2.0 | env5_nopot | combined | 9.81 | 14.47 | 11.38 | 30.3 | 0.0488 | 0.909 | [-0.58, +0.10] | [-1.19, -0.21] | [-2.33, -1.25] | [-0.68, +0.06] | [-1.77, +0.05] | [-1.27, +0.53] |
| mse_features | 50 | 0.25 | env5_nopot | combined | 9.92 | 14.55 | 10.83 | 28.5 | 0.0508 | 0.879 | [-0.54, -0.09] | [-0.80, +0.12] | [-2.41, -0.95] | [-0.65, -0.16] | [-1.65, +0.27] | [-1.15, +0.70] |
| mse_features | 50 | 0.5 | env5_nopot | combined | 9.89 | 14.47 | 10.79 | 28.4 | 0.0501 | 0.883 | [-0.62, -0.09] | [-0.89, +0.07] | [-2.51, -0.99] | [-0.74, -0.17] | [-1.67, +0.22] | [-1.20, +0.69] |
| mse_features | 50 | 1.0 | env5_nopot | combined | 9.90 | 14.44 | 10.81 | 28.4 | 0.0494 | 0.886 | [-0.66, -0.07] | [-0.92, +0.05] | [-2.52, -0.95] | [-0.76, -0.14] | [-1.65, +0.22] | [-1.21, +0.70] |
| mse_features | 50 | 2.0 | env5_nopot | combined | 9.89 | 14.42 | 10.81 | 28.5 | 0.0489 | 0.887 | [-0.68, -0.05] | [-0.96, +0.04] | [-2.55, -0.83] | [-0.79, -0.13] | [-1.66, +0.23] | [-1.22, +0.70] |
| pdal | 50 | 0.25 | env6 | image | 9.73 | 14.57 | 11.41 | 30.6 | 0.0498 | 0.901 | [-0.49, -0.13] | [-0.94, -0.26] | [-1.95, -1.23] | [-0.56, -0.15] | [-1.81, +0.01] | [-1.26, +0.43] |
| pdal | 50 | 0.5 | env6 | image | 9.75 | 14.52 | 11.37 | 30.5 | 0.0494 | 0.902 | [-0.47, -0.09] | [-1.01, -0.29] | [-2.06, -1.35] | [-0.55, -0.12] | [-1.78, +0.02] | [-1.23, +0.42] |
| pdal | 50 | 1.0 | env6 | image | 9.77 | 14.51 | 11.38 | 30.5 | 0.0494 | 0.902 | [-0.46, -0.05] | [-1.03, -0.29] | [-2.10, -1.26] | [-0.56, -0.08] | [-1.75, +0.02] | [-1.21, +0.44] |
| pdal | 50 | 2.0 | env6 | image | 9.78 | 14.51 | 11.39 | 30.5 | 0.0495 | 0.902 | [-0.48, -0.02] | [-1.03, -0.30] | [-2.05, -1.25] | [-0.57, -0.04] | [-1.73, +0.03] | [-1.21, +0.46] |

w = 0 reproduction (max |ΔI24| difference against the stored products): {'pdal': 0.0, 'mse_features': 0.0}

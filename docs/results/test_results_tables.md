## H3 calibration (seed mean)

| Method | Brier | Reliability | Resolution | ECE | Mean p |
|---|---|---|---|---|---|
| PDAL + kNN (train database) | 0.0713 | 0.0020 | 0.0066 | 0.031 | 0.069 |
| MSE regression head (direct) | 0.0792 | 0.0123 | 0.0081 | 0.055 | 0.084 |
| Frozen ImageNet + kNN | 0.0809 | 0.0054 | 0.0034 | 0.046 | 0.129 |
| PDAL + kNN, operational (train + 2023 database) | 0.0718 | 0.0027 | 0.0061 | 0.037 | 0.073 |

## Main table: eval-eligible windows

| Method | n (storms, RI) | ΔI24 MAE (kt) | Skill vs persistence | MAE on RI cases (kt) | Nowcast MAE (kt) | Brier | BSS | ROC-AUC | Hit rate / FAR at 0.115 | PDAL − method, ΔI24 MAE |
|---|---|---|---|---|---|---|---|---|---|---|
| PDAL + kNN (train database) | 530 (43, 44) | 13.09 [11.04, 15.34] | 0.18 [0.12, 0.25] | 29.3 [21.4, 34.7] | 8.08 [6.63, 9.40] | 0.0713 [0.0433, 0.1052] | 0.06 [-0.04, 0.14] | 0.753 [0.671, 0.839] | 0.58 / 0.80 | – |
| MSE features + kNN | 530 (43, 44) | 13.47 [11.43, 15.70] | 0.16 [0.09, 0.23] | 27.4 [18.9, 32.9] | 8.27 [7.01, 9.58] | 0.0736 [0.0470, 0.1048] | 0.03 [-0.21, 0.18] | 0.772 [0.693, 0.850] | 0.61 / 0.78 | -0.39 [-0.69, -0.09] |
| MSE regression head (direct) | 530 (43, 44) | 14.97 [13.20, 16.96] | 0.06 [-0.04, 0.15] | 23.2 [15.8, 28.4] | 10.06 [9.28, 10.91] | 0.0792 [0.0517, 0.1115] | -0.04 [-0.37, 0.14] | 0.787 [0.712, 0.854] | 0.55 / 0.76 | -1.88 [-2.72, -1.07] |
| Frozen ImageNet + kNN | 530 (43, 44) | 15.13 [13.20, 17.42] | 0.05 [-0.03, 0.12] | 29.6 [23.0, 34.0] | 9.51 [7.94, 11.34] | 0.0809 [0.0556, 0.1106] | -0.06 [-0.30, 0.06] | 0.662 [0.557, 0.746] | 0.70 / 0.87 | -2.04 [-2.97, -1.23] |
| Persistence | 530 (43, 44) | 15.95 [13.42, 18.72] | 0.00 [0.00, 0.00] | 40.3 [34.0, 44.5] | – | 0.0830 [0.0435, 0.1282] | -0.09 [-0.13, 0.01] | 0.500 [0.500, 0.500] | – | -2.86 [-4.19, -1.75] |
| 12 h trend | 530 (43, 44) | 17.10 [14.24, 20.29] | -0.07 [-0.19, 0.04] | 20.6 [16.9, 23.3] | – | 0.1472 [0.0979, 0.2023] | -0.93 [-1.69, -0.48] | 0.620 [0.521, 0.687] | – | -4.01 [-5.76, -2.44] |
| PDAL + kNN, operational (train + 2023 database) | 530 (43, 44) | 13.22 [11.20, 15.43] | 0.17 [0.11, 0.24] | 29.1 [21.2, 34.4] | 7.84 [6.53, 9.08] | 0.0718 [0.0440, 0.1058] | 0.06 [-0.06, 0.14] | 0.749 [0.667, 0.837] | 0.58 / 0.81 | -0.13 [-0.23, -0.03] |

## Sensitivity: t+24 h tropical filter (evaluation and retrieval database)

| Method | n (storms, RI) | ΔI24 MAE (kt) | Skill vs persistence | MAE on RI cases (kt) | Nowcast MAE (kt) | Brier | BSS | ROC-AUC | Hit rate / FAR at 0.115 | PDAL − method, ΔI24 MAE |
|---|---|---|---|---|---|---|---|---|---|---|
| PDAL + kNN (train database) | 431 (41, 44) | 13.40 [11.21, 15.73] | 0.16 [0.08, 0.23] | 28.6 [21.0, 33.9] | 8.45 [6.95, 9.96] | 0.0874 [0.0548, 0.1255] | 0.05 [-0.08, 0.13] | 0.714 [0.628, 0.797] | 0.58 / 0.80 | – |
| MSE regression head (direct) | 431 (41, 44) | 14.71 [12.70, 16.87] | 0.08 [-0.03, 0.17] | 23.2 [15.9, 28.5] | 10.07 [9.17, 11.06] | 0.0967 [0.0657, 0.1332] | -0.05 [-0.41, 0.12] | 0.753 [0.669, 0.825] | 0.55 / 0.75 | -1.31 [-1.99, -0.61] |
| Frozen ImageNet + kNN | 431 (41, 44) | 14.85 [12.72, 17.21] | 0.07 [-0.02, 0.14] | 28.7 [22.3, 33.5] | 10.03 [8.33, 11.99] | 0.0984 [0.0699, 0.1312] | -0.07 [-0.34, 0.06] | 0.615 [0.490, 0.698] | 0.73 / 0.87 | -1.45 [-2.32, -0.83] |
| Persistence | 431 (41, 44) | 16.01 [13.18, 19.03] | 0.00 [0.00, 0.00] | 40.3 [34.1, 45.2] | – | 0.1021 [0.0557, 0.1562] | -0.11 [-0.15, -0.03] | 0.500 [0.500, 0.500] | – | -2.61 [-3.97, -1.15] |
| 12 h trend | 431 (41, 44) | 18.07 [14.80, 21.65] | -0.13 [-0.28, -0.00] | 20.6 [17.0, 23.3] | – | 0.1787 [0.1200, 0.2467] | -0.95 [-1.72, -0.50] | 0.608 [0.505, 0.680] | – | -4.68 [-6.75, -2.94] |

## NHC OFCL (upper reference): 523 of 530 eval windows have a forecast

| Method | n (storms, RI) | ΔI24 MAE (kt) | Skill vs persistence | MAE on RI cases (kt) | Nowcast MAE (kt) | Brier | BSS | ROC-AUC | Hit rate / FAR at 0.115 | PDAL − method, ΔI24 MAE |
|---|---|---|---|---|---|---|---|---|---|---|
| PDAL + kNN (train database) | 523 (43, 44) | 13.19 [11.15, 15.48] | 0.18 [0.12, 0.25] | 29.3 [21.4, 34.7] | 8.11 [6.65, 9.45] | 0.0722 [0.0441, 0.1074] | 0.06 [-0.04, 0.14] | 0.751 [0.669, 0.838] | 0.58 / 0.80 | – |
| MSE regression head (direct) | 523 (43, 44) | 15.08 [13.35, 17.07] | 0.06 [-0.04, 0.15] | 23.2 [15.8, 28.4] | 10.01 [9.24, 10.88] | 0.0802 [0.0524, 0.1121] | -0.04 [-0.36, 0.14] | 0.785 [0.710, 0.854] | 0.55 / 0.76 | -1.90 [-2.76, -1.09] |
| NHC OFCL (upper reference) | 523 (43, 44) | 8.34 [7.23, 9.41] | 0.48 [0.42, 0.54] | 17.0 [12.0, 20.2] | 1.60 [1.35, 1.86] | 0.0707 [0.0413, 0.1027] | 0.08 [-0.14, 0.25] | 0.641 [0.552, 0.709] | 0.30 / 0.32 | +4.85 [+3.38, +6.33] |
| Persistence | 523 (43, 44) | 16.08 [13.53, 18.87] | 0.00 [0.00, 0.00] | 40.3 [34.0, 44.5] | – | 0.0841 [0.0439, 0.1299] | -0.09 [-0.13, 0.01] | 0.500 [0.500, 0.500] | – | -2.90 [-4.25, -1.77] |

OFCL's hit rate / FAR is for its yes/no forecast (ΔI24 ≥ 30 kt).

## Decisions: the two pre-committed test comparisons (docs/results/test_plan.md)

Eval-eligible windows: 530 (43 storms). Paired storm bootstrap, 1000 resamples, seed 0, 3-seed mean inside each resample. Pass = the whole 95% CI below zero. Two rule comparisons; no other test claims.

| Rule | Comparison (first − second) | First | Second | Difference | 95% CI | Verdict |
|---|---|---|---|---|---|---|
| primary | MSE features + kNN - the same pinned MSE network's regression head, dI24 MAE (kt) | 13.47 | 14.97 | -1.50 | [-2.29, -0.78] | **PASS** |
| secondary | PDAL + kNN - arm E, nowcast I_t MAE (kt) | 8.08 | 7.79 | +0.29 | [-0.41, +1.01] | **FAIL** |

Arm E nowcast MAE per seed (kt): 7.72 / 7.53 / 8.11; seed mean 7.79.

## SHIPS-IR baselines (reported, no pass rule): 512 of 530 eval windows have complete environment, SHIPS IR and 12 h history

Dropped: no environment 0, missing IR only 1, no 12 h history 17. GBTs refitted on 2535 train rows (2017–2022) with the pinned env v1 hyperparameters.

| Method | n (storms, RI) | ΔI24 MAE (kt) | Skill vs persistence | MAE on RI cases (kt) | Nowcast MAE (kt) | Brier | BSS | ROC-AUC | Hit rate / FAR at 0.115 | PDAL − method, ΔI24 MAE |
|---|---|---|---|---|---|---|---|---|---|---|
| PDAL + kNN (train database) | 512 (43, 43) | 13.29 [11.24, 15.59] | 0.17 [0.11, 0.24] | 29.7 [21.9, 34.8] | 8.13 [6.66, 9.50] | 0.0723 [0.0433, 0.1061] | 0.06 [-0.04, 0.14] | 0.752 [0.672, 0.839] | – | – |
| SHIPS-IR GBT (env v1, refitted) | 512 (43, 43) | 11.72 [10.07, 13.52] | 0.27 [0.18, 0.34] | 23.6 [18.7, 28.2] | – | 0.0645 [0.0461, 0.0844] | 0.16 [-0.17, 0.35] | 0.865 [0.780, 0.920] | – | – |
| SHIPS-IR + analogs GBT (PDAL-rr; env v1, refitted) | 512 (43, 43) | 11.87 [10.00, 13.78] | 0.26 [0.18, 0.34] | 24.4 [18.0, 29.6] | – | 0.0660 [0.0428, 0.0913] | 0.14 [-0.14, 0.34] | 0.859 [0.795, 0.917] | – | – |
| Persistence | 512 (43, 43) | 15.97 [13.37, 18.82] | 0.00 [0.00, 0.00] | 40.6 [34.2, 44.6] | – | 0.0840 [0.0433, 0.1309] | -0.09 [-0.13, 0.01] | 0.500 [0.500, 0.500] | – | – |


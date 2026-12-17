Verification v1 (leave-one-season-out, seasons 2017–2023). Comparisons 1–2: 3134 held-out eval-eligible windows (217 storms); comparison 3: 3062 windows (214 storms). Storm bootstrap 1000, seed 0. CIs reported: 35 (27 differences, 8 single-arm); rule comparisons: 3, no multiplicity correction.

## Rule comparisons

| Comparison | Metric | First − second | 95% CI | Verdict |
|---|---|---|---|---|
| MSE features + kNN − MSE head | ΔI24 MAE (kt) | -1.74 | **[-2.21, -1.29]** | PASS |
| PDAL + kNN − arm E | nowcast I_t MAE (kt) | -0.68 | **[-1.20, -0.18]** | PASS |
| analog 80% interval − quantile SHIPS-IR 80% interval | |coverage − 0.80| | -0.024 | [-0.065, +0.019] | FAIL |

## Pooled table (each arm with its own CI)

| Arm | Metric | Value [95% CI] |
|---|---|---|
| MSE features + kNN | ΔI24 MAE (kt) | 11.55 [10.82, 12.27] |
| MSE head | ΔI24 MAE (kt) | 13.29 [12.51, 14.09] |
| PDAL + kNN | nowcast I_t MAE (kt) | 7.88 [7.29, 8.47] |
| arm E | nowcast I_t MAE (kt) | 8.56 [7.97, 9.20] |
| analog 80% interval | |coverage − 0.80| | 0.025 [0.003, 0.048] |
| quantile SHIPS-IR 80% interval | |coverage − 0.80| | 0.048 [0.025, 0.073] |
| analog 80% interval | 80% coverage | 0.825 [0.800, 0.848] |
| quantile SHIPS-IR 80% interval | 80% coverage | 0.752 [0.727, 0.775] |

## Per season (descriptive; within-season storm-bootstrap CIs)

**MSE features + kNN − MSE head** (ΔI24 MAE (kt)). Seasons won by MSE features + kNN: 7 of 7.

| Season | n (storms) | MSE features + kNN | MSE head | Difference [95% CI] |
|---|---|---|---|---|
| 2017 | 442 (28) | 12.44 | 13.94 | -1.50 **[-2.42, -0.47]** |
| 2018 | 509 (33) | 13.29 | 14.82 | -1.53 **[-3.06, -0.32]** |
| 2019 | 322 (22) | 11.13 | 11.51 | -0.38 [-0.79, +0.07] |
| 2020 | 479 (41) | 10.48 | 12.24 | -1.76 **[-2.68, -0.82]** |
| 2021 | 381 (32) | 11.72 | 14.36 | -2.64 **[-4.53, -0.52]** |
| 2022 | 433 (30) | 10.21 | 12.30 | -2.09 **[-3.01, -1.24]** |
| 2023 | 568 (31) | 11.32 | 13.34 | -2.02 **[-3.14, -1.10]** |

**PDAL + kNN − arm E** (nowcast I_t MAE (kt)). Seasons won by PDAL + kNN: 3 of 7.

| Season | n (storms) | PDAL + kNN | arm E | Difference [95% CI] |
|---|---|---|---|---|
| 2017 | 442 (28) | 9.93 | 9.52 | +0.41 [-0.50, +1.11] |
| 2018 | 509 (33) | 8.19 | 9.60 | -1.41 **[-2.79, -0.05]** |
| 2019 | 322 (22) | 7.14 | 6.98 | +0.16 [-0.86, +1.21] |
| 2020 | 479 (41) | 7.55 | 7.25 | +0.30 [-0.49, +1.10] |
| 2021 | 381 (32) | 8.16 | 8.13 | +0.03 [-1.41, +1.24] |
| 2022 | 433 (30) | 7.05 | 11.18 | -4.13 **[-5.60, -2.77]** |
| 2023 | 568 (31) | 7.14 | 7.17 | -0.03 [-0.93, +0.87] |

**analog 80% interval − quantile SHIPS-IR 80% interval** (|coverage − 0.80|). Seasons won by analog 80% interval: 5 of 7.

| Season | n (storms) | analog 80% interval | quantile SHIPS-IR 80% interval | Difference [95% CI] |
|---|---|---|---|---|
| 2017 | 429 (27) | 0.032 | 0.066 | -0.034 [-0.117, +0.057] |
| 2018 | 504 (33) | 0.054 | 0.102 | -0.048 [-0.095, +0.006] |
| 2019 | 316 (22) | 0.006 | 0.075 | -0.070 [-0.102, +0.043] |
| 2020 | 472 (40) | 0.035 | 0.052 | -0.017 [-0.098, +0.070] |
| 2021 | 370 (31) | 0.005 | 0.046 | -0.041 [-0.084, +0.048] |
| 2022 | 425 (30) | 0.075 | 0.035 | +0.040 [-0.011, +0.078] |
| 2023 | 546 (31) | 0.074 | 0.033 | +0.041 [-0.071, +0.106] |

## Driven by 2023? (descriptive: the six folds 2017–2022)

| Comparison | Six-fold n | Six-fold difference [95% CI] | 2023-driven |
|---|---|---|---|
| MSE features + kNN − MSE head | 2566 | -1.68 **[-2.23, -1.21]** | no |
| PDAL + kNN − arm E | 2566 | -0.83 **[-1.45, -0.24]** | no |
| analog 80% interval − quantile SHIPS-IR 80% interval | 2516 | -0.038 [-0.072, +0.010] | n/a (does not pass pooled) |

## Fold-2023 implementation gates

PASS: `{"1_hard": true, "2_loop": true, "3_bands": true}`; n eval {'mse': 568, 'E': 568, 'pdal': 568, 'tables_va': 568}; MSE loss max rel. diff 0.0768, E 0.1645; head ΔI24 MAE {'fold': 13.341241738977509, 'pinned': 11.58983407777457}; E nowcast MAE {'fold': 7.173448450548548, 'pinned': 6.991116171178054}; PDAL kNN nowcast MAE {'fold': 7.1408299828996755, 'pinned': 6.901270853429459}.

Amendment 2: gate-3 bands from fold-2023 seeds [1, 2, 3] (min − 1, max + 1 kt): {"mse_head_dI24_mae": [11.283402037920746, 15.174708518254375], "E_nowcast_mae": [5.793330328565248, 8.533877941478096], "pdal_knn_nowcast_mae": [5.901270853429459, 7.901270853429459]}; seed values {"mse_head_dI24_mae": [14.174708518254375, 12.283402037920746, 12.407211047923347], "E_nowcast_mae": [6.793330328565248, 7.533877941478096, 7.240167080988766]}; loss tolerance {"mse": 0.189, "E": 0.185}.

Comparison 3 reproduction of explore_v1 (n 3,062, coverages 0.825 / 0.752): PASS — n 3062, analogs 0.8246, quantile 0.7518.

## Training and resources

| Model | Epochs | Train windows | Train min | Queue PEAK system RAM | PEAK GPU (GB) |
|---|---|---|---|---|---|
| f2017_mse | 21 | 6612 | 5.2 | 65.7% | 2.76 |
| f2017_E | 32 | 6612 | 5.0 | 62.7% | 1.13 |
| f2018_mse | 21 | 6416 | 4.7 | 58.2% | 2.76 |
| f2018_E | 33 | 6416 | 5.0 | 58.4% | 1.13 |
| f2019_mse | 21 | 6711 | 5.0 | 62.6% | 2.76 |
| f2019_E | 31 | 6711 | 5.0 | 61.4% | 1.13 |
| f2020_mse | 21 | 6320 | 4.7 | 62.7% | 2.76 |
| f2020_E | 33 | 6320 | 5.0 | 62.0% | 1.13 |
| f2021_mse | 21 | 6504 | 4.7 | 59.9% | 2.76 |
| f2021_E | 32 | 6504 | 5.0 | 58.5% | 1.13 |
| f2022_mse | 21 | 6478 | 4.8 | 60.0% | 2.76 |
| f2022_E | 32 | 6478 | 4.9 | 59.3% | 1.13 |
| f2023_mse | 21 | 6091 | 2.5 | 61.1% | 2.75 |
| f2023_E | 34 | 6091 | 2.9 | 62.9% | 1.13 |

Other jobs (queue PEAK): f2023_pdal 0.0% / GPU 0.05 GB; f2023_intervals 60.1% / GPU 0.02 GB; f2023_seed1_mse 67.1% / GPU 2.75 GB; f2023_seed1_E 67.4% / GPU 1.13 GB; f2023_seed2_mse 68.0% / GPU 2.76 GB; f2023_seed2_E 66.3% / GPU 1.13 GB; f2023_seed3_mse 67.0% / GPU 2.76 GB; f2023_seed3_E 66.7% / GPU 1.13 GB; f2017_pdal 0.0% / GPU 0.05 GB; f2017_intervals 55.6% / GPU 0.02 GB; f2018_pdal 0.0% / GPU 0.05 GB; f2018_intervals 55.9% / GPU 0.02 GB; f2019_pdal 0.0% / GPU 0.05 GB; f2019_intervals 58.9% / GPU 0.02 GB; f2020_pdal 0.0% / GPU 0.05 GB; f2020_intervals 58.0% / GPU 0.02 GB; f2021_pdal 57.4% / GPU 0.05 GB; f2021_intervals 57.1% / GPU 0.02 GB; f2022_pdal 55.8% / GPU 0.05 GB; f2022_intervals 55.7% / GPU 0.02 GB; report 55.9% / GPU 0.02 GB

Pauses and RAM waits (0):


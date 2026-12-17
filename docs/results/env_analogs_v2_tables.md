Pooled held-out eval windows: 3062 (214 storms, 2017–2023); subgroups {'all': 3062, 'intensifying': 974, 'young': 733, 'ri': 253}. CI-bearing differences: 67 (rule comparisons: 2).

| Arm | ΔI24 MAE | Intensifying | < 48 h | RI cases | RI Brier | ROC-AUC |
|---|---|---|---|---|---|---|
| Persistence | 13.84 [12.71, 14.87] | 22.04 | 15.37 | 40.0 | 0.0826 | 0.500 [0.500, 0.500] |
| env GBT | 10.52 [9.89, 11.11] | 13.74 | 10.79 | 23.8 | 0.0616 | 0.862 [0.827, 0.894] |
| SHIPS-IR GBT | 10.59 [9.94, 11.17] | 13.74 | 10.85 | 24.2 | 0.0632 | 0.854 [0.816, 0.888] |
| env + analogs (PDAL-rr) | 10.46 [9.78, 11.09] | 13.93 | 11.00 | 22.7 | 0.0636 | 0.857 [0.821, 0.890] |
| SHIPS-IR + analogs (PDAL-rr) | 10.50 [9.82, 11.10] | 13.78 | 10.92 | 22.4 | 0.0625 | 0.862 [0.827, 0.894] |
| Env-re-ranked PDAL analogs alone | 10.92 [10.25, 11.59] | 14.68 | 10.99 | 26.1 | 0.0636 | 0.833 [0.790, 0.871] |

Paired differences (95% storm-bootstrap CI; bold = excludes zero):

| Comparison | ΔI24 MAE | Intensifying | < 48 h | RI cases | RI Brier | ROC-AUC |
|---|---|---|---|---|---|---|
| SHIPS-IR + analogs (PDAL-rr) − SHIPS-IR GBT | -0.10 [-0.41, +0.20] | [-0.59, +0.65] | [-0.51, +0.74] | **[-3.3, -0.2]** | [-0.0048, +0.0034] | [-0.016, +0.032] |
| env + analogs (PDAL-rr) − env GBT | -0.06 [-0.39, +0.25] | [-0.44, +0.78] | [-0.43, +0.83] | [-2.7, +0.4] | [-0.0029, +0.0068] | [-0.026, +0.018] |
| Env-re-ranked PDAL analogs alone − SHIPS-IR GBT | +0.33 [-0.00, +0.69] | **[+0.27, +1.63]** | [-0.52, +0.84] | **[+0.4, +3.3]** | [-0.0038, +0.0044] | [-0.054, +0.012] |
| Env-re-ranked PDAL analogs alone − env GBT | +0.41 **[+0.02, +0.76]** | **[+0.22, +1.60]** | [-0.44, +0.89] | **[+0.9, +3.7]** | [-0.0026, +0.0065] | [-0.062, +0.002] |

Per season (held out). Seasons where SHIPS-IR + analogs has the lower point MAE: 4 of 7.

| Season | n (storms) | Persistence | env | SHIPS-IR | env + analogs | SHIPS-IR + analogs | Analogs alone | SHIPS-IR + analogs − SHIPS-IR |
|---|---|---|---|---|---|---|---|---|
| 2017 | 429 (27) | 14.74 | 10.82 | 10.89 | 11.61 | 11.61 | 12.10 | +0.73 **[+0.02, +1.43]** |
| 2018 | 504 (33) | 16.47 | 12.13 | 12.07 | 12.09 | 12.20 | 13.33 | +0.13 [-0.57, +0.73] |
| 2019 | 316 (22) | 13.16 | 10.76 | 10.59 | 10.45 | 10.33 | 10.90 | -0.26 [-1.01, +0.43] |
| 2020 | 472 (40) | 13.59 | 9.84 | 9.99 | 9.39 | 9.50 | 9.90 | -0.49 [-1.32, +0.33] |
| 2021 | 370 (31) | 12.55 | 9.94 | 10.56 | 10.12 | 10.19 | 10.40 | -0.36 [-1.48, +0.70] |
| 2022 | 425 (30) | 12.98 | 9.93 | 9.95 | 10.21 | 10.31 | 10.03 | +0.36 [-0.31, +1.04] |
| 2023 | 546 (31) | 12.87 | 10.08 | 10.05 | 9.38 | 9.36 | 9.72 | -0.69 **[-1.37, -0.08]** |

Encoders (fixed 12 epochs): 2017: 1.6 min, peak RAM 67.3%, GPU 2.76 GB, 2018: 1.6 min, peak RAM 67.3%, GPU 2.76 GB, 2019: 1.6 min, peak RAM 67.0%, GPU 2.76 GB, 2020: 1.6 min, peak RAM 67.0%, GPU 2.76 GB, 2021: 1.6 min, peak RAM 67.4%, GPU 2.76 GB, 2022: 1.6 min, peak RAM 67.6%, GPU 2.76 GB, 2023: 1.5 min, peak RAM 68.6%, GPU 2.76 GB

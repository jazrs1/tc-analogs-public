# Test run by basin (descriptive; the pooled rule comparisons are the only test claims)

## AL

| Comparison (first − second) | First | Second | Difference [95% CI] |
|---|---|---|---|
| MSE features + kNN - the same pinned MSE network's regression head, dI24 MAE (kt) | 14.19 | 14.77 | -0.58 [-1.58, +0.34] |
| PDAL + kNN - arm E, nowcast I_t MAE (kt) | 9.23 | 8.43 | +0.80 [-0.34, +1.86] |

| Set | Method | n (storms, RI) | ΔI24 MAE (kt) [95% CI] | Nowcast MAE (kt) |
|---|---|---|---|---|
| main | pdal | 208 (19, 23) | 13.77 [9.60, 17.98] | 9.23 |
| main | mse_knn | 208 (19, 23) | 14.19 [9.91, 18.55] | 9.66 |
| main | mse | 208 (19, 23) | 14.77 [10.95, 18.74] | 10.93 |
| main | frozen_raw | 208 (19, 23) | 14.67 [10.83, 18.79] | 11.23 |
| main | persistence | 208 (19, 23) | 17.24 [12.92, 22.11] | – |
| main | trend | 208 (19, 23) | 18.97 [13.92, 25.26] | – |
| main | oper | 208 (19, 23) | 13.86 [9.70, 18.04] | 8.87 |
| ofcl | pdal | 203 (19, 23) | 13.96 [9.75, 18.33] | 9.35 |
| ofcl | mse | 203 (19, 23) | 14.96 [11.06, 19.07] | 10.93 |
| ofcl | ofcl | 203 (19, 23) | 8.65 [6.80, 10.60] | 1.65 |
| ofcl | persistence | 203 (19, 23) | 17.49 [13.19, 22.40] | – |
| ships | pdal | 203 (19, 23) | 13.91 [9.73, 18.21] | 9.32 |
| ships | shipsir | 203 (19, 23) | 12.69 [9.67, 15.96] | – |
| ships | shipsir_pdalrr | 203 (19, 23) | 12.98 [9.50, 16.73] | – |
| ships | persistence | 203 (19, 23) | 17.34 [12.96, 22.18] | – |

## EP

| Comparison (first − second) | First | Second | Difference [95% CI] |
|---|---|---|---|
| MSE features + kNN - the same pinned MSE network's regression head, dI24 MAE (kt) | 13.01 | 15.11 | -2.09 [-3.15, -1.16] |
| PDAL + kNN - arm E, nowcast I_t MAE (kt) | 7.33 | 7.37 | -0.04 [-0.83, +0.86] |

| Set | Method | n (storms, RI) | ΔI24 MAE (kt) [95% CI] | Nowcast MAE (kt) |
|---|---|---|---|---|
| main | pdal | 322 (24, 21) | 12.65 [10.50, 14.67] | 7.33 |
| main | mse_knn | 322 (24, 21) | 13.01 [11.01, 14.93] | 7.38 |
| main | mse | 322 (24, 21) | 15.11 [13.41, 16.95] | 9.50 |
| main | frozen_raw | 322 (24, 21) | 15.42 [13.22, 17.96] | 8.40 |
| main | persistence | 322 (24, 21) | 15.12 [11.91, 18.50] | – |
| main | trend | 322 (24, 21) | 15.90 [12.64, 19.09] | – |
| main | oper | 322 (24, 21) | 12.81 [10.72, 14.83] | 7.17 |
| ofcl | pdal | 320 (24, 21) | 12.69 [10.55, 14.68] | 7.32 |
| ofcl | mse | 320 (24, 21) | 15.16 [13.46, 16.99] | 9.43 |
| ofcl | ofcl | 320 (24, 21) | 8.14 [6.80, 9.41] | 1.56 |
| ofcl | persistence | 320 (24, 21) | 15.19 [11.99, 18.52] | – |
| ships | pdal | 309 (24, 20) | 12.88 [10.70, 14.95] | 7.35 |
| ships | shipsir | 309 (24, 20) | 11.09 [9.10, 12.99] | – |
| ships | shipsir_pdalrr | 309 (24, 20) | 11.14 [9.14, 12.93] | – |
| ships | persistence | 309 (24, 20) | 15.06 [11.87, 18.49] | – |


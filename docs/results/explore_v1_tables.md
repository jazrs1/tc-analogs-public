CI-bearing differences: 34; rule comparisons: 5.

### a. Probabilistic analogs vs quantile SHIPS-IR (ΔI24, kt)

| Setting | Method | CRPS (19-quantile) | Exact ensemble CRPS | 80% cov | 80% width | 90% cov | 90% width | Spread–skill ρ |
|---|---|---|---|---|---|---|---|---|
| validation (n=546, 31 storms) | analogs | 7.383 | 7.057 | 0.872 | 32.4 | 0.926 | 42.5 | 0.311 |
| validation (n=546, 31 storms) | quantile_shipsir | 7.456 | nan | 0.716 | 27.0 | 0.817 | 34.0 | 0.284 |
| validation | analogs − quantile | -0.073 [-0.499, +0.480] | | +0.156 **[+0.115, +0.193]** | | +0.109 **[+0.067, +0.152]** | | |
| loso (n=3062, 214 storms) | analogs | 8.195 | 7.829 | 0.825 | 31.9 | 0.903 | 42.2 | 0.276 |
| loso (n=3062, 214 storms) | quantile_shipsir | 8.048 | nan | 0.752 | 30.9 | 0.851 | 39.7 | 0.326 |
| loso | analogs − quantile | +0.147 [-0.068, +0.366] | | +0.073 **[+0.052, +0.093]** | | +0.052 **[+0.037, +0.067]** | | |

### b. Longer leads (ΔI_L MAE, kt)

| Lead | n (storms) | Persistence | SHIPS-IR | SHIPS-IR + analogs | Analogs alone | SHIPS-IR + analogs − SHIPS-IR | Analogs − SHIPS-IR | Intensifying: SHIPS-IR + analogs − SHIPS-IR |
|---|---|---|---|---|---|---|---|---|
| 48 h | 500 (29) | 19.85 | 15.99 | 15.42 | 14.65 | -0.57 [-1.48, +0.10] | -1.34 [-2.96, +0.01] | -0.06 [-1.36, +1.15] |
| 72 h | 440 (28) | 23.16 | 19.53 | 18.86 | 17.56 | -0.67 **[-1.36, -0.00]** | -1.96 [-3.83, +0.04] | -0.22 [-0.95, +0.66] |

### c. 24 h-history encoder (506 of 546 validation windows with 24 h history, 31 storms; database 5474 train windows; 2301 GBT training rows)

| Arm | ΔI24 MAE | Intensifying | < 48 h | RI cases |
|---|---|---|---|---|
| shipsir | 9.33 | 13.53 | 10.70 | 26.6 |
| shipsir+3frame | 9.03 | 13.92 | 10.60 | 26.2 |
| 3frame | 9.42 | 14.31 | 11.46 | 31.1 |
| shipsir+hist24 | 9.10 | 12.82 | 9.50 | 21.5 |
| hist24 | 9.33 | 12.99 | 10.33 | 25.6 |

| Difference | ΔI24 MAE | Intensifying | < 48 h | RI cases |
|---|---|---|---|---|
| shipsir+hist24-shipsir | -0.24 [-0.87, +0.47] | -0.71 [-2.37, +1.24] | -1.20 [-2.84, +0.49] | -5.14 [-10.05, +0.94] |
| shipsir+3frame-shipsir | -0.31 [-0.85, +0.31] | +0.39 [-0.87, +1.94] | -0.11 [-1.26, +1.13] | -0.37 [-4.05, +3.66] |
| shipsir+hist24-shipsir+3frame | +0.07 [-0.28, +0.43] | -1.10 [-2.31, +0.02] | -1.09 [-2.76, +0.43] | -4.77 **[-8.25, -1.35]** |
| hist24-3frame | -0.09 [-0.40, +0.23] | -1.32 **[-2.25, -0.23]** | -1.13 [-2.45, +0.28] | -5.44 **[-8.10, -2.06]** |

Encoders: [{"best_epoch": 8, "epochs_run": 16, "best_sel": 10.28350337160173, "train_min": 8.822305238246917, "peak_ram_pct": 58.5, "max_gpu_gb": 2.94}, {"best_epoch": 8, "epochs_run": 16, "best_sel": 10.538737180933163, "train_min": 8.753542951742808, "peak_ram_pct": 57.4, "max_gpu_gb": 2.95}, {"best_epoch": 32, "epochs_run": 40, "best_sel": 9.905984224026646, "train_min": 21.378173371156056, "peak_ram_pct": 58.9, "max_gpu_gb": 2.95}]

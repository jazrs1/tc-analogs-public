# Test results: the single 2024–2025 test run (Path A)

Run on 2026-12-17 from `integration/nov15` at `acde98e`, exactly as written in `test_plan.md`:

```
.venv\Scripts\python.exe -m tc_analogs.final_run --split test --final-test-run
```

- Settings: `TC_ANALOGS_WORKERS=0`, BelowNormal priority, one run, exit code 0. Nothing in the plan, the pass rules,
  the checkpoints or the comparisons was changed.
- The label-free `--preflight` was rerun first. Its output is identical to the committed 2026-11-15 pre-flight
  (1,305 kept windows from 43 storms, 530 eval-eligible, complete lead-0 SHIPS 532 of 534, a-decks 49 of 49).
- Outputs: `<exports>/final_test/results.json` (SHA-256 `45c5ca81…140fdcd4`) and `tables.md`
  (SHA-256 `0515cf60…cbe89830`), copied unchanged to `test_results_tables.md`.
- Every number below is from those two files, except the per-basin section (`test_results_by_basin.md`, see there).

## The two pre-committed rule comparisons (the only test claims)

530 eval-eligible windows from 43 storms. Paired 95% storm bootstrap: 1,000 resamples of whole storms, seed 0, 3-seed
mean inside each resample. Pass = the whole CI below zero.

| Rule | Comparison (first − second) | First | Second | Difference [95% CI] | Verdict |
|---|---|---|---|---|---|
| Primary | MSE features + kNN − the same pinned MSE network's regression head, ΔI24 MAE (kt) | 13.47 | 14.97 | **−1.50 [−2.29, −0.78]** | **PASS** |
| Secondary | PDAL + kNN − arm E, nowcast I_t MAE (kt) | 8.08 | 7.79 | +0.29 [−0.41, +1.01] | **FAIL** |

- **Primary: PASS.** Retrieval from the network's own features beats the same network's regression head on 24 h
  intensity change in 2024–2025, as it did on 2023 (−1.12 [−1.68, −0.61], descriptive) and out of season in LOSO
  (−1.74 [−2.21, −1.29], 7 of 7 seasons; `verify_v1.md`).
- **Secondary: FAIL, reported as pre-committed.** Arm E (ResNet-18 on the single frame t, L1) is ahead on the
  nowcast point estimate, as it was on 2023 (+0.29 [−0.37, +1.03]). The narrow LOSO pass (−0.68 [−1.20, −0.18],
  carried by 2022 and 2018) did not carry over to the test years.
- Arm E nowcast MAE per seed: 7.72 / 7.53 / 8.11 kt; seed mean 7.79.
- Two rule comparisons were made; each is read on its own, with no multiplicity correction.

## Main table (descriptive): eval-eligible windows

Seed mean with 95% storm-bootstrap CI. "PDAL − method" is the paired ΔI24 MAE difference. RI = ΔI24 ≥ 30 kt.

| Method | n (storms, RI) | ΔI24 MAE (kt) | Skill vs persistence | MAE on RI cases (kt) | Nowcast MAE (kt) | Brier | ROC-AUC | PDAL − method |
|---|---|---|---|---|---|---|---|---|
| PDAL + kNN (train database) | 530 (43, 44) | 13.09 [11.04, 15.34] | 0.18 [0.12, 0.25] | 29.3 [21.4, 34.7] | 8.08 [6.63, 9.40] | 0.0713 | 0.753 | – |
| MSE features + kNN | 530 (43, 44) | 13.47 [11.43, 15.70] | 0.16 [0.09, 0.23] | 27.4 [18.9, 32.9] | 8.27 [7.01, 9.58] | 0.0736 | 0.772 | −0.39 [−0.69, −0.09] |
| MSE regression head (direct) | 530 (43, 44) | 14.97 [13.20, 16.96] | 0.06 [−0.04, 0.15] | 23.2 [15.8, 28.4] | 10.06 [9.28, 10.91] | 0.0792 | 0.787 | −1.88 [−2.72, −1.07] |
| Frozen ImageNet + kNN | 530 (43, 44) | 15.13 [13.20, 17.42] | 0.05 [−0.03, 0.12] | 29.6 [23.0, 34.0] | 9.51 [7.94, 11.34] | 0.0809 | 0.662 | −2.04 [−2.97, −1.23] |
| Persistence | 530 (43, 44) | 15.95 [13.42, 18.72] | 0.00 | 40.3 [34.0, 44.5] | – | 0.0830 | 0.500 | −2.86 [−4.19, −1.75] |
| 12 h trend | 530 (43, 44) | 17.10 [14.24, 20.29] | −0.07 [−0.19, 0.04] | 20.6 [16.9, 23.3] | – | 0.1472 | 0.620 | −4.01 [−5.76, −2.44] |
| PDAL + kNN, operational (train + 2023 database) | 530 (43, 44) | 13.22 [11.20, 15.43] | 0.17 [0.11, 0.24] | 29.1 [21.2, 34.4] | 7.84 [6.53, 9.08] | 0.0718 | 0.749 | −0.13 [−0.23, −0.03] |

- **RI shrinkage.** The retrieval arms have the lowest overall error but large errors on the 44 RI windows (27–30 kt).
  Neighbour averaging pulls RI forecasts toward the mean; the regression head (23.2) and the 12 h trend (20.6) do
  better on RI cases alone.
- **RI probability at the fixed threshold 0.115** (hit rate / false-alarm ratio, seeds pooled): PDAL + kNN
  0.58 / 0.80; MSE features + kNN 0.61 / 0.78; MSE head 0.55 / 0.76; frozen ImageNet 0.70 / 0.87.
- **H3 calibration (seed mean):** PDAL + kNN Brier 0.0713, reliability 0.0020, ECE 0.031, mean p 0.069; MSE head
  0.0792 / 0.0123 / 0.055 / 0.084 (`test_results_tables.md`).
- **Sensitivity (t + 24 h tropical filter, 431 windows from 41 storms):** PDAL + kNN 13.40, MSE head 14.71,
  persistence 16.01 kt; PDAL − MSE head −1.31 [−1.99, −0.61].

## Baselines

### SHIPS-IR (reported, no pass rule)

512 of 530 eval windows have complete environment, SHIPS IR and 12 h history (dropped: no environment 0, missing
IR only 1, no 12 h history 17). GBTs refitted deterministically on the 2,535 train rows (2017–2022) with the pinned
env v1 hyperparameters.

| Method | n (storms, RI) | ΔI24 MAE (kt) | Skill vs persistence | MAE on RI cases (kt) | Brier | ROC-AUC |
|---|---|---|---|---|---|---|
| PDAL + kNN (train database) | 512 (43, 43) | 13.29 [11.24, 15.59] | 0.17 [0.11, 0.24] | 29.7 [21.9, 34.8] | 0.0723 | 0.752 |
| SHIPS-IR GBT | 512 (43, 43) | **11.72 [10.07, 13.52]** | 0.27 [0.18, 0.34] | 23.6 [18.7, 28.2] | 0.0645 | 0.865 |
| SHIPS-IR + analogs GBT (PDAL-rr) | 512 (43, 43) | 11.87 [10.00, 13.78] | 0.26 [0.18, 0.34] | 24.4 [18.0, 29.6] | 0.0660 | 0.859 |
| Persistence | 512 (43, 43) | 15.97 [13.37, 18.82] | 0.00 | 40.6 [34.2, 44.6] | 0.0840 | 0.500 |

- SHIPS-IR is better than every image-only arm on ΔI24 and on RI discrimination.
- **Adding the analogs to SHIPS-IR does not help** (11.87 vs 11.72 kt; Brier 0.0660 vs 0.0645), as in LOSO
  (−0.10 kt [−0.41, +0.20], env v2). No paired CI for this difference is produced by the run.

### NHC OFCL (upper reference, not a competitor)

523 of 530 eval windows have a matched OFCL forecast (stamped at the anchor time).

| Method | n (storms, RI) | ΔI24 MAE (kt) | Nowcast MAE (kt) | MAE on RI cases (kt) | PDAL − method |
|---|---|---|---|---|---|
| PDAL + kNN | 523 (43, 44) | 13.19 [11.15, 15.48] | 8.11 | 29.3 | – |
| MSE regression head | 523 (43, 44) | 15.08 [13.35, 17.07] | 10.01 | 23.2 | −1.90 [−2.76, −1.09] |
| NHC OFCL | 523 (43, 44) | **8.34 [7.23, 9.41]** | 1.60 | 17.0 | +4.85 [+3.38, +6.33] |
| Persistence | 523 (43, 44) | 16.08 [13.53, 18.87] | – | 40.3 | −2.90 [−4.25, −1.77] |

OFCL is far ahead. Its τ = 0 intensity (nowcast 1.60 kt) is an analysed value with information the satellite-only
arms do not have, and the stamp precedes the advisory's issue by about 3 h.

## Per basin (descriptive only; `test_results_by_basin.md`)

Computed after the run by `scripts/final_test_by_basin.py`. It reruns the same code path with the same hash-checked
checkpoints into `<exports>/final_test_by_basin/` (never `final_test/`); the rerun's `tables.md` is byte-identical
to the test run's, and the stored decisions are reproduced exactly. Then the same statistics are computed per
basin. These are not test claims.

| Basin | Windows (storms, RI) | Primary: MSE kNN − MSE head | Secondary: PDAL kNN − arm E | PDAL kNN ΔI24 | SHIPS-IR ΔI24 | OFCL ΔI24 |
|---|---|---|---|---|---|---|
| Atlantic | 208 (19, 23) | −0.58 [−1.58, +0.34] | +0.80 [−0.34, +1.86] | 13.77 | 12.69 (n 203) | 8.65 (n 203) |
| East Pacific | 322 (24, 21) | −2.09 [−3.15, −1.16] | −0.04 [−0.83, +0.86] | 12.65 | 11.09 (n 309) | 8.14 (n 320) |

The pooled primary result is carried mostly by the East Pacific; in the Atlantic alone the CI crosses zero.

## The 6 test storms with no usable window

49 test storms; 43 have at least one kept window. From the label-free pre-flight (`final_test_preflight/preflight.json`,
per storm; frozen filters: all 11 frames from t − 6 h to t + 24 h present, not over land at t or t + 24 h, TS/HU at t):

| Storm | Candidate windows (all frames present) | Removed: land | Removed: not TS/HU at t | Reason |
|---|---|---|---|---|
| AL012024 | 0 | 0 | 0 | No window with all 11 frames present |
| AL032024 | 0 | 0 | 0 | No window with all 11 frames present |
| AL022025 | 3 | 2 | 1 | Over land, or not TS/HU at t |
| AL152024 | 1 | 1 | 0 | Over land |
| AL172024 | 7 | 0 | 7 | Not TS/HU at t |
| EP112024 | 5 | 0 | 5 | Not TS/HU at t |

## Not produced by the run

The test versions of the paper figures and the ρ column of Table 2 (`test_plan.md`, "Not produced by the command").

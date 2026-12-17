# Environment-aware analogs v2 (leave-one-season-out): results

Rule: `env_v2_rule.md` (commit 8279817, written before any v2 result). The folds are 2017–2023; the 2024–2025
test years were never read.
- Full tables: `env_analogs_v2_tables.md` (a copy of `data/exports/env_v2/results_tables.md`).
- Per-fold tuned settings and the storm list: `data/exports/env_v2/results.json`.

## Verdict

| Rule | Comparison (pooled, 3,062 windows, 214 storms) | ΔI24 MAE diff (kt) | 95% storm-bootstrap CI | Verdict |
|---|---|---|---|---|
| Primary | SHIPS-IR + analogs − SHIPS-IR GBT | −0.10 | [−0.41, +0.20] | **FAIL** |
| Secondary | env + analogs − env GBT | −0.06 | [−0.39, +0.25] | **FAIL** |

**Seasons won** (descriptive): 4 of 7 (2019, 2020, 2021 and 2023).

## Pooled arms (ΔI24 MAE, kt)

| Arm | MAE | Intensifying | < 48 h | RI cases | RI Brier | AUC |
|---|---|---|---|---|---|---|
| Persistence | 13.84 | 22.04 | 15.37 | 40.0 | 0.0826 | 0.500 |
| env GBT | 10.52 | 13.74 | 10.79 | 23.8 | 0.0616 | 0.862 |
| SHIPS-IR GBT | 10.59 | 13.74 | 10.85 | 24.2 | 0.0632 | 0.854 |
| env + analogs | 10.46 | 13.93 | 11.00 | 22.7 | 0.0636 | 0.857 |
| SHIPS-IR + analogs | 10.50 | 13.78 | 10.92 | 22.4 | 0.0625 | 0.862 |
| Analogs alone | 10.92 | 14.68 | 10.99 | 26.1 | 0.0636 | 0.833 |

**Descriptive differences:**
- **RI cases:** SHIPS-IR + analogs − SHIPS-IR has a CI of [−3.3, −0.2] kt (point about −1.8), the one subgroup
  with a CI below zero. It is one of 67 CI-bearing differences, so read it as a lead, not a finding.
- **Analogs alone:** 0.33 kt worse than SHIPS-IR (CI [−0.00, +0.69]) and 0.41 kt worse than env
  ([+0.02, +0.76]).

## Per season

| Season | n (storms) | SHIPS-IR | SHIPS-IR + analogs | Diff [within-season CI] |
|---|---|---|---|---|
| 2017 | 429 (27) | 10.89 | 11.61 | +0.73 [+0.02, +1.43] |
| 2018 | 504 (33) | 12.07 | 12.20 | +0.13 [−0.57, +0.73] |
| 2019 | 316 (22) | 10.59 | 10.33 | −0.26 [−1.01, +0.43] |
| 2020 | 472 (40) | 9.99 | 9.50 | −0.49 [−1.32, +0.33] |
| 2021 | 370 (31) | 10.56 | 10.19 | −0.36 [−1.48, +0.70] |
| 2022 | 425 (30) | 9.95 | 10.31 | +0.36 [−0.31, +1.04] |
| 2023 | 546 (31) | 10.05 | 9.36 | −0.69 [−1.37, −0.08] |

## Reading

- **2023 stands out, as disclosed in the rule.** It is the one season where the combined arm wins with a CI
  below zero, and it is the season the frozen configuration and the v1 feature set were chosen on.
  - The six seasons that never touched their held-out year average +0.02 kt (unweighted), split three each way, with
    2017 significantly worse.
  - So env v1's validation gain (−0.35 kt) is largely 2023-specific, or selection-optimistic.
- **The implementation gates (fold 2023) all passed:**
  - 546 held-out windows, persistence 12.87;
  - train loss within 0.3% per epoch of the pinned run (limit 5%);
  - SHIPS-IR 10.05 (band 9.72 ± 0.5);
  - analogs alone 9.72 (band 9.69 ± 1.0).
- **SHIPS-IR vs env.** The SHIPS-IR GBT is no better than the env GBT pooled (10.59 vs 10.52).

## Resources

- **Encoders:** each fold's encoder trained for 1.5–1.6 min (12 fixed epochs), on GPU at 2.76 GB.
- **RAM:** the queue monitor (`data/exports/env_v2/resources.log`) recorded per-encoder peaks of 76–80% system RAM
  (highest: enc_2020, 80.3%, process tree 12.0 GB), during the embedding pass with 2 data-loader workers. The
  in-process RAM checks saw at most 68.6%. No LOSO job paused; the margin to the 88% stop was about 8 points.
- **Folds:** the GBT tuning took under 30 s per fold.
- **Run time:** the whole LOSO run took about 17 min, including the smoke run.

**Comparison count:** 2 rule comparisons, and 67 CI-bearing differences in total.

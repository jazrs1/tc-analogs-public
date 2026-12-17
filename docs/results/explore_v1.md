# Exploration v1: results

Rules: `explore_rules.md` (commit 803f2e7, written before any exploration result). The data are validation (2023)
and the env v2 leave-one-season-out folds; the 2024–2025 test years were never read.
- Full tables: `explore_v1_tables.md` (a copy of `data/exports/explore_v1/results_tables.md`).
- Spread–skill figure: `figures/explore_spread_skill.png`.

## Verdicts (5 rule comparisons; 34 CI-bearing differences in total)

| Rule | Comparison | Point | 95% storm-bootstrap CI | Verdict |
|---|---|---|---|---|
| a primary | LOSO analog CRPS − quantile SHIPS-IR CRPS (kt) | +0.147 | [−0.068, +0.366] | FAIL |
| a secondary | validation, same | −0.073 | [−0.499, +0.480] | FAIL |
| b, 48 h | SHIPS-IR + analogs − SHIPS-IR, ΔI48 MAE (kt) | −0.57 | [−1.48, +0.10] | FAIL |
| b, 72 h | SHIPS-IR + analogs − SHIPS-IR, ΔI72 MAE (kt) | −0.67 | [−1.362, −0.003] | **PASS (marginal)** |
| c | SHIPS-IR + 24 h-history analogs − SHIPS-IR, ΔI24 MAE (kt) | −0.24 | [−0.87, +0.47] | FAIL |

**Rule b passes on the letter of the rule, but read it with care.**
- The CI's upper end is −0.003 kt.
- Either of two leads was allowed to pass. With a Bonferroni correction for those 2, it would not pass.
- It rests on 440 windows from 28 storms, all in 2023, the season on which the analog configuration (k, w, λ) was
  chosen.
- The analogs are retrieved by a 24 h-trained embedding and simply read out at 72 h.

So this is a lead to confirm out of season, not a result.

## a. Probabilistic analogs

| Setting | Method | CRPS | 80% coverage / width | 90% coverage / width | Spread–skill ρ |
|---|---|---|---|---|---|
| validation (546) | analogs | 7.38 | 0.87 / 32.4 | 0.93 / 42.5 | 0.31 |
| validation | quantile SHIPS-IR | 7.46 | 0.72 / 27.0 | 0.82 / 34.0 | 0.28 |
| LOSO (3,062) | analogs | 8.20 | 0.83 / 31.9 | 0.90 / 42.2 | 0.28 |
| LOSO | quantile SHIPS-IR | 8.05 | 0.75 / 30.9 | 0.85 / 39.7 | 0.33 |

- **CRPS:** the two methods tie.
- **Coverage:** the analog intervals are better calibrated. The coverage differences are positive with CIs above
  zero in both settings, and in LOSO the analogs sit near nominal: 0.83 at 80% and 0.90 at 90%.
- **Quantile GBT:** it under-covers, as quantile GBTs often do.
- This is descriptive only, because the rule was CRPS.
- The exact ensemble CRPS of the analogs is 7.06 on validation and 7.83 in LOSO.

## b. Longer leads (validation)

| Lead | n (storms) | Persistence | SHIPS-IR | SHIPS-IR + analogs | Analogs alone |
|---|---|---|---|---|---|
| 48 h | 500 (29) | 19.85 | 15.99 | 15.42 | 14.65 |
| 72 h | 440 (28) | 23.16 | 19.53 | 18.86 | 17.56 |

- **Analogs alone (descriptive):** they have the lowest point MAE at both leads (−1.34 and −1.96 kt vs SHIPS-IR),
  but both CIs just touch zero.
- **The SHIPS-IR GBT at these leads:**
  - it uses t = 0 predictors only and trains on 2,349 and 2,060 rows;
  - it is a weak baseline here; at 72 h its CI against persistence includes zero.
- **Dropped windows:** none had to be dropped for lack of a valid neighbour. On average 45 (48 h) and 38 (72 h)
  of the 50 neighbours had a fix at their own t+L.

## c. 24 h-history encoder (506 of the 546 windows have a 24 h history)

| Arm | ΔI24 MAE | Intensifying | < 48 h | RI cases |
|---|---|---|---|---|
| SHIPS-IR (refit) | 9.33 | 13.53 | 10.70 | 26.6 |
| SHIPS-IR + 3-frame analogs | 9.03 | 13.92 | 10.60 | 26.2 |
| SHIPS-IR + 24 h-history analogs | 9.10 | 12.82 | 9.50 | 21.5 |
| 3-frame analogs alone | 9.42 | 14.31 | 11.46 | 31.1 |
| 24 h-history analogs alone | 9.33 | 12.99 | 10.33 | 25.6 |

- **Overall:** the 24 h history does not help (−0.09 kt standalone vs 3-frame, CI including zero).
- **Subgroups (descriptive):** it does better on intensifying cases (standalone −1.32 kt [−2.25, −0.23]) and on RI
  cases (standalone −5.44 kt [−8.10, −2.06]; inside SHIPS-IR + analogs −4.77 kt [−8.25, −1.35]).
- This fits the RI-case signal in env v2. With at most 37 RI windows from a few storms, and among 34 descriptive CIs, it is
  a hypothesis to test.
- **Encoder runs:**

  | Seed | Best epoch / epochs run | Minutes |
  |---|---|---|
  | 0 | 8 / 16 | 8.8 |
  | 1 | 8 / 16 | 8.8 |
  | 2 | 32 / 40 | 21.4 |

## Incidents and resources

- **RAM pause.** The first try at the hist24 seed-0 encoder hit the 88% RAM stop (90.9%) during its first
  evaluation pass, with 2 data-loader workers.
  - I stopped my own queue and restarted it with `TC_ANALOGS_WORKERS=0`, as the safety rules allow.
  - Finished folds and encoders were skipped, the fold-2023 gates re-checked identically, and the encoder
    resumed via its last.pt logic.
- **Peaks:** the restarted queue peaked at 59.1% system RAM, 4.14 GB process tree and 2.95 GB GPU.
- **Run time:** exploration took 0.72 h.

# Verification v1 (leave-one-season-out, 2017–2023): results

Rule: `verify_rule.md` (commit 8fb7ba2, written before any result), with amendment 1 (d69d5ef) and amendment 2
(1fdcb9a), each written before the runs it governs. The 2024–2025 test years were never read.
- Full tables: `verify_v1_tables.md`.
- The data are the held-out eval windows of 7 folds, one seed per fold, with unselected final-epoch weights.
- Comparisons 1–2 use 3,134 windows (217 storms); comparison 3 uses 3,062 windows (214 storms).
- CIs come from a storm bootstrap (1,000 resamples, seed 0). There are 3 rule comparisons and no multiplicity
  correction.

## Verdicts

| # | Comparison (first − second) | Metric | Difference | 95% CI | Seasons won | Six-fold (2017–2022) | Verdict |
|---|---|---|---|---|---|---|---|
| 1 | MSE features + kNN − the same network's MSE head | ΔI24 MAE (kt) | −1.74 | [−2.21, −1.29] | 7 of 7 | −1.68 [−2.23, −1.21] | **PASS** |
| 2 | PDAL + kNN − arm E | nowcast MAE (kt) | −0.68 | [−1.20, −0.18] | 3 of 7 | −0.83 [−1.45, −0.24] | **PASS** |
| 3 | analog 80% interval − quantile SHIPS-IR 80% interval | \|coverage − 0.80\| | −0.024 | [−0.065, +0.019] | 5 of 7 | −0.038 [−0.072, +0.010] | **FAIL** |

Neither passing comparison is 2023-driven under the rule's definition: the six-fold CI excludes zero in both.

**Pooled values:**
- MSE features + kNN 11.55 kt, against the MSE head's 13.29 kt;
- PDAL + kNN 7.88 kt, against arm E's 8.56 kt;
- 80% coverage: analogs 0.825, against quantile SHIPS-IR 0.752.

## What the verdicts say

**1. Retrieval beats regression on the same network, and the result holds up.**
- It is the most robust result in the verification: kNN on the penultimate features beats the network's own
  regression head in every season.
- The per-season gain runs from −0.38 kt (2019, CI includes zero) to −2.64 kt (2021).
- It holds without 2023.
- The original evidence for it was 2023 only, with no pre-committed rule. It now has a pre-committed
  leave-one-season-out test.
- **Caveat:** the heads here are unselected epoch-21 weights. On 2023, three extra seeds put the head's ΔI24 MAE at
  12.28–14.17 kt (amendment 2), so a single fold run carries about ±1 kt of seed noise. Pooled over 7 folds, the gain
  is still about 1.7 kt.

**2. PDAL beats arm E on the nowcast, but only two seasons carry it.**
- It passes the rule, but PDAL wins only 3 of 7 seasons.
- The pooled gain comes mostly from 2022 (−4.13 kt, where arm E's fold model has an unusually high 11.18 kt) and 2018
  (−1.41 kt).
- In the other five seasons the difference is within ±0.41 kt and every CI includes zero.
- With one unselected seed per fold, one poor arm E run can drive this. Treat it as weaker than comparison 1:
  passing, but not broad.

**3. The analog interval is not better calibrated than quantile SHIPS-IR under leave-one-season-out.**
- The analog 80% interval covers 0.825 against SHIPS-IR's 0.752 (a closer-to-nominal point value in 5 of 7 seasons).
- The CI of the calibration-error difference includes zero, so this comparison fails.
- The pooled coverages reproduce `explore_v1` exactly (the reproduction check passed).

## Gates and resources

- **Fold 2023** (amendment 2): gate 1 PASS (568 windows, original split). Gate 2 PASS at amendment 1's thresholds
  (MSE 7.7% ≤ 18.9%, arm E 16.4% ≤ 18.5%).
- **Gate 3** PASS against the seed bands:

  | Model (2-worker fold-2023 run) | Value (kt) | Band (kt) | Seeds 1 / 2 / 3 (kt) |
  |---|---|---|---|
  | MSE head ΔI24 MAE | 13.34 | [11.28, 15.17] | 14.17 / 12.28 / 12.41 |
  | Arm E nowcast | 7.17 | [5.79, 8.53] | 6.79 / 7.53 / 7.24 |
  | PDAL kNN nowcast | 7.14 | pinned ± 1 = [5.90, 7.90] | — |

- **Settings:** the judged fold-2023 run used 2 workers (amendment 1). The 3 seeds and folds 2017–2022 used 0 workers
  at daytime settings (BelowNormal, 80% RAM stop). There were no pauses and no RAM waits.
- **Time:** 5 min per model, 1.55 h of queue time in all.
- **Peaks:** system RAM 68.0%, GPU 2.76 GB.
- **Report fix:** the report first printed the amendment-1 gate record (FAIL), because it read `gates_2023.json`. It
  now reads `gates_2023_amendment2.json`, the gate that decided the run, and prints the seed bands. No result changed.

## Disclosure: data-loader workers

The judged fold-2023 models (MSE network, arm E) were trained with 2 data-loader workers (amendment 1). The 3 extra
fold-2023 seeds that set the gate-3 bands, and all fold models for 2017–2022, were trained with 0 workers (the
daytime settings that applied under amendment 2). The recipe, data, epochs and selection rule are identical; the
worker count changes only the random stream (augmentation and sampling draws).

Why this does not change the verdicts:
- **The worker effect is smaller than the seed effect.** On fold 2023, the same recipe at 0 workers (the excluded
  first run) and at 2 workers gave MSE-head ΔI24 MAE 12.04 and 13.34 kt (difference 1.30 kt) and arm E nowcast 7.25
  and 7.17 kt (0.08 kt). The three 0-worker seeds alone span 12.28–14.17 kt (1.89 kt) and 6.79–7.53 kt (0.74 kt).
  So switching workers moves a run by less than changing its seed does, and the 0-worker first run also lies inside
  both seed bands ([11.28, 15.17] and [5.79, 8.53] kt).
- **The verdicts hold on the 0-worker folds alone.** The six folds 2017–2022 are all 0-worker. On them,
  comparison 1 is −1.68 kt [−2.23, −1.21] and comparison 2 is −0.83 kt [−1.45, −0.24], both with the CI below zero
  (the "Driven by 2023?" table). The single 2-worker fold, 2023, agrees in sign for comparison 1 (−2.02 kt) and is
  near zero for comparison 2 (−0.03 kt).
- **Comparison 3 involves no model trained here:** its intervals come from the env v2 fold embeddings and the
  explore_v1 quantile GBT, and its pooled coverages reproduce explore_v1 exactly.

## History: the two stops before amendment 2

Rule: `verify_rule.md` (commit 8fb7ba2, written before any result). The 2024–2025 test years were never read.

### Status

**No verdict on any of the 3 rule comparisons.** The rule requires fold 2023 to run first, and the queue to stop
before the other folds if any implementation gate fails. Gate 2 (loop checks) failed, so folds 2017–2022 were not
run and no report was produced. I did not loosen or replace the gate after it fired. That decision is the user's
(see the end).

### Gate results (fold 2023, 05:23Z, 2026-11-14)

| Gate | Result |
|---|---|
| 1. Hard: 568 eval-eligible 2023 windows; fold 2023 trains on exactly the original train split | PASS (568 for MSE, E and PDAL; windows match) |
| 2. Loop: per-epoch train loss within 5% of the pinned seed-0 log | **FAIL**: MSE max 9.2% (epochs 1–21), arm E max 13.8% (epochs 1–34) |
| 3. Sanity bands (±1.0 kt of the pinned seed-0 value on the same windows) | PASS: MSE head ΔI24 12.04 vs 11.59; arm E nowcast 7.25 vs 6.99; PDAL kNN nowcast 7.14 vs 6.90 |

The band values in gate 3 are the fold-2023 values of the arms in comparisons 1 and 2. They were printed by the
gate line before I could avoid seeing them. They are one season of seven and decided nothing here.

### Diagnosis (no further training was done)

**Per-epoch train-loss differences against the pinned seed-0 run:**
- MSE: epoch 1 +0.0%; later epochs balanced in sign, from −9.2% to +5.0%.
- Arm E: epoch 1 −0.2%; later epochs mostly negative (mean about −3%), from −13.8% to +8.3%.

**The same check between the pinned runs' own seeds** (identical code, a different random stream):

| Pinned comparison | Max \|per-epoch difference\| | Mean difference | Epoch 1 |
|---|---|---|---|
| mse_lr3e-4_s1 vs s0 (epochs 1–21) | 18.9% | +6.3% | +2.5% |
| mse_lr3e-4_s2 vs s0 | 10.8% | +0.5% | +4.6% |
| E_s1 vs s0 (epochs 1–34) | 15.0% | −5.0% | −0.5% |
| E_s2 vs s0 | 18.5% | −4.1% | −1.1% |

**Reading:**
- The fold runs' deviations (9.2% and 13.8%) are inside the spread between pinned seeds. Arm E's one-sided
  offset (about −3%) is also the size of the pinned seeds' own offsets (−4% to −5%).
- So the 5% limit is tighter than the run-to-run noise of these recipes whenever the random stream differs.
- The likely source of that difference is the daytime setting `TC_ANALOGS_WORKERS=0`. With 0 workers, the
  augmentation and loader random draws happen in the main process instead of in 2 worker processes, so the
  training stream cannot match the pinned 2-worker run.
- The env v2 PDAL loop check passed at 0.3% because it ran with 2 workers. The daytime rules fix workers at 0, so
  I see no implementation change that would restore an exact stream under those settings.
- I found no other code difference, but I did not prove that the stream is the only cause.

### Decision for the user (the remaining six folds take about 1.5 h)

Either:

**(a) Accept a noise-floor loop check.** The fold run's maximum per-epoch deviation must lie within the pinned
seeds' own maximum spread: 18.9% for MSE, 18.5% for E.
- The fold-2023 runs already satisfy this, so the queue resumes from fold 2017. Fold 2023's outputs are kept.

**(b) Allow a gate-only rerun of fold 2023 at 2 workers** (outside the daytime setting, about 10 min), to test
whether an exact stream brings the loop check under 5%.
- If it does, the remaining folds run at 0 workers.

Either choice would be written into `verify_rule.md` as a dated amendment before anything resumes.

### Resources

- **Smoke test:** a forced RAM stop and a PAUSE file, both inside training, each resumed from `last.pt`.
- **Fold-2023 runs:** MSE 5 min, E 5 min, all at 0 workers and BelowNormal priority.
- **Peaks:** system RAM 62.9%, process tree 3.53 GB.
- No pauses in the full run.

### Amendment 1 rerun (2026-11-14, 05:37–05:44Z): STOPPED again, now at gate 3

Following `verify_rule.md` amendment 1 (the user's decision), fold 2023 was rerun alone with 2 data-loader workers
and the 88% RAM stop. The failed 0-worker outputs were kept in `data/exports/verify_v1/f2023_w0_gatefail`.

| Gate | 0-worker run (first) | 2-worker rerun |
|---|---|---|
| 1. Hard (568 windows, original split) | PASS | PASS |
| 2. Loop: max per-epoch loss deviation, MSE / E (limit 5%; amendment step 2: 18.9% / 18.5%) | 9.2% / 13.8% | 7.7% / 16.4% |
| 3. MSE head ΔI24 MAE within ±1.0 kt of the pinned 11.59 | 12.04 (PASS) | **13.34 (FAIL)** |
| 3. Arm E nowcast within ±1.0 kt of the pinned 6.99 | 7.25 (PASS) | 7.17 (PASS) |
| 3. PDAL kNN nowcast within ±1.0 kt of the pinned 6.90 | 7.14 (PASS) | 7.14 (PASS) |

**Why it stopped.**
- The amendment's step 2 replaces only gate 2's threshold, and states that gates 1 and 3 are unchanged and must
  pass on the rerun.
- Gate 3 failed on the 2-worker rerun, so the queue stopped before the other six folds, as written.
- I did not adopt any further change on my own.

**What the numbers say:**
- **No exact replay at 2 workers either.** The 0-worker run reproduces the pinned run's epoch-1 loss exactly
  (1.524565). The 2-worker run already differs at epoch 1 (1.549977). So the random stream is not replayed at 2
  workers either, and the loop check stays above 5% in both runs.
- **Gate 3 compares an unselected model with selected ones.** The pinned MSE seeds were *selected* on 2023: their
  head ΔI24 MAE on the 568 windows is 11.59, 11.60 and 11.72. The fold run keeps its *unselected* epoch-21
  weights, so the band compares an unselected run with selected ones. That costs 0.45 kt in one run and 1.75 kt
  in the other. With one seed it is hard to separate this from bad luck.

**Decision for the user (the remaining six folds take about 1 h at 2 workers, 3 min per model):**
- **(c) Use the 0-worker fold-2023 run.** It passes gate 1, gate 3 and amendment step 2's gate 2. Run 2017–2022 at
  0 or 2 workers.
- **(d) Widen gate 3's MSE band.** It would be set to the run-to-run spread of unselected final-epoch models, for
  example from 2–3 more fold-2023 seeds (about 10 min). Then decide.
- **(e) Stop verification here.** Report comparisons 1–3 as untested under leave-one-season-out. Comparison 3's
  point values already exist from `explore_v1`.

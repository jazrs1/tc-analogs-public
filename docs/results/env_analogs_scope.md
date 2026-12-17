# Environment-aware analogs: scope (research and checks only, no modelling)

**Date: 2026-11-12, branch `feature/v2`.**
- **Data source.** The SHIPS developmental database (CIRA, 7-day files, updated 2026-10-21):
  `https://rammb-data.cira.colostate.edu/ships/data/{AL,EP}/lsdiag{a,e}_1982_2025_sat_ts_7day.txt`.
  Downloaded to `data/raw/ships/` (gitignored, 1.1 GB).
- **Field definitions.** From CIRA's "File Format and Predictor Descriptions" (`ships_predictor_file_2026.pdf`, same
  folder).
- **Coverage script.** `scripts/ships_coverage.py`, output in `ships_coverage.json`. It reads only the t = 0 column
  of each case, and matches our storms by ID. No window, image or label of any split was read.

## 1. Coverage

**Every analog storm has SHIPS cases** in both basins and every split:

| Split | Atlantic | East Pacific |
|---|---|---|
| Train | 111/111 | 110/110 |
| Validation | 19/19 | 15/15 |
| Test | 24/24 | 25/25 |

SHIPS cases per year: one per 6-hourly synoptic time while the storm is tropical or subtropical. The predictor
columns show the share of cases present at t = 0.

| Basin | Year | Cases | Storms | SHDC | DSST | RSST | NOHC | SOHC | COHC | RHMD | VMPI |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AL | 2017 | 441 | 18 | 100% | 100% | 100% | 100% | 0% | 100% | 100% | 100% |
| AL | 2018 | 410 | 16 | 100% | 100% | 100% | 100% | 0% | 100% | 100% | 100% |
| AL | 2019 | 334 | 20 | 100% | 100% | 100% | 100% | 0% | 100% | 100% | 100% |
| AL | 2020 | 630 | 31 | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| AL | 2021 | 407 | 21 | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| AL | 2022 | 295 | 16 | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| AL | 2023 | 478 | 21 | 100% | 100% | **0%** | 100% | 100% | 100% | 100% | 100% |
| AL | **2024** | 355 | 18 | 100% | 100% | **0%** | **40.8%** | 100% | 100% | 100% | 100% |
| AL | **2025** | 253 | 13 | 100% | 100% | **0%** | **0%** | 100% | 100% | 100% | 100% |
| EP | 2017 | 363 | 20 | 100% | 100% | 100% | 100% | 0% | 100% | 100% | 100% |
| EP | 2018 | 585 | 25 | 100% | 100% | 100% | 100% | 0% | 100% | 100% | 100% |
| EP | 2019 | 334 | 20 | 100% | 100% | 100% | 100% | 0% | 100% | 100% | 100% |
| EP | 2020 | 299 | 21 | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| EP | 2021 | 324 | 19 | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| EP | 2022 | 393 | 19 | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| EP | 2023 | 368 | 20 | 100% | 100% | **0%** | 100% | 100% | 100% | 100% | 100% |
| EP | **2024** | 216 | 14 | 100% | 100% | **0%** | **68.1%** | 100% | 100% | 100% | 100% |
| EP | **2025** | 342 | 18 | 100% | 100% | **0%** | **0%** | 100% | 100% | 100% | 100% |

- **Complete in every year and basin, test years included:** shear (SHDC), daily SST (DSST), mid-level humidity
  (RHMD) and potential intensity (VMPI).
- **Real-time ocean heat content is the gap.** Each option is missing something different (corrected
  2026-11-12; an earlier version misread SOHC's columns):
  - **NOHC (NCODA)** is complete for 2017–2023, partial in 2024 (41% Atlantic, 68% East Pacific) and absent in
    2025.
  - **SOHC (NESDIS)** is absent for 2017–2019 (half of the training years) and complete for 2020–2025.
    - On 2020–2023 cases its values are real: 91–166 distinct values, correlated with NOHC at r = 0.85
      (Atlantic) and 0.78 (East Pacific).
    - It is offset from NOHC (median |difference| 11–15 kJ cm⁻²), so the two products cannot be mixed.
    - 2024–2025 SOHC values were not inspected.
  - **COHC (climatology)** is complete for every year, but it is not real time.
  - Under the "drop, never impute" rule:
    - NOHC would drop every 2025 test window and about half the 2024 ones from the environment arms;
    - SOHC would drop 2017–2019 from training.
- **RSST stops after 2022.** DSST, the daily Reynolds SST, is the consistent SST.
- **The coverage figures are SHIPS cases, not our windows.** Window-level coverage (train/validation only)
  belongs to the implementation step.

## 2. Predictors and exact SHIPS fields

| Predictor | SHIPS field | Definition (CIRA doc) | Units in file | Notes |
|---|---|---|---|---|
| 850–200 hPa vertical wind shear | **SHDC** | 850–200 hPa shear magnitude, vortex removed, 0–500 km from the 850 hPa vortex centre | kt × 10 | SHRD (200–800 km, vortex not removed) is the classic SHIPS alternative |
| Sea surface temperature | **DSST** | daily Reynolds SST at the centre (age in days after the label) | °C × 10 | RSST (weekly Reynolds) stops after 2022 |
| Ocean heat content | **NOHC** (real time) or **COHC** (climatology) | NCODA OHC relative to the 26 °C isotherm / 2005–2010 NCODA climatology | kJ cm⁻² | NOHC is missing for 2025 (see above) |
| Mid-level relative humidity | **RHMD** | 700–500 hPa RH, 200–800 km | % | RHLO (850–700) and RHHI (500–300) are also available |
| Maximum potential intensity | **VMPI** | Bister and Emanuel (1998) MPI | kt | – |
| Intensification potential | VMPI − VMAX | derived: MPI minus current intensity | kt | VMAX at t = 0 is the best-track intensity, the same as our label I_t |

**Time alignment with our windows.**
- **SHIPS cases** are at 00, 06, 12 and 18 UTC. Each record holds values at −12, −6, 0, +6 … +168 h relative to the
  case time, in 5-character columns. The t = 0 column is characters 11–15, and the field name is in columns
  157–160.
- **Eval windows match directly.** Our eval-eligible windows are anchored at 6-hourly best-track fixes, so each has
  an exact SHIPS case at its anchor time t (storm ID plus time).
- **Off-synoptic anchors have no case.** About half of all training windows are anchored at 03, 09, 15 or 21 UTC.
  Without interpolation, the environment arms use only synoptic anchors: about 3,000 train windows and all 568
  validation eval windows.
- **Leakage.**
  - The developmental file holds analysis values along the best track at future lead times (+6 h and later). Only
    the t = 0 column may be read.
  - Even t = 0 uses the final best-track position and intensity, and a global analysis. That is slightly better
    information than an operational forecaster has at t, and should be stated.
  - VMPI − VMAX also gives the environment arms the true current intensity, which the image-only arms must
    estimate.
- **Storm type.** SHIPS sets its predictors to missing for non-tropical cases (types 0 and 3). Our windows require
  TS/HU at t, so this rarely matters.

## 3. Two designs

### (a) Retrieve by image embedding, then re-rank by environmental similarity (no training)

**Method.**
- Take the top N (for example 200) analogs by image distance from a saved embedding (PDAL or MSE features).
- Re-rank them by d_img + w × d_env, where d_env is the Euclidean distance between standardized environment
  vectors (training statistics).
- Keep the top k, one per storm, and form the same products. w = 0 reproduces the current forecast exactly.

**Pros.**
- No retraining: it reuses the pinned checkpoints and stored train embeddings.
- It is cheap: a few minutes per setting.
- It stays interpretable: each analog also matches the environment, which a forecaster can check.
- It directly targets the documented failure: RI onsets whose analogs looked alike but sat in a hostile
  environment.

**Cons.**
- w, N and k are tuned on the same 31 validation storms, so there is more selection on validation.
- It can only re-rank analogs that already look alike. If no environmentally matched analog is among the top N,
  it cannot help.
- The two distances live on different scales, and the trade-off is a single scalar.

**Effort.** About 1–2 days.
- Parser and window matching with a leakage test: half a day.
- Re-ranking and a w grid: half a day.
- An environment-only baseline (linear and gradient-boosted): half a day.
- Report: half a day.

### (b) Train the embedding with environment as input or label

**Variants.**
- **b1, input.** Concatenate the standardized environment vector to the pooled image features before the head.
- **b2, label.** Extend the PDAL label to (z(I_t), z(ΔI24), μ·z(env)) so that distances respect the environment.

**Pros.**
- The network can learn interactions between structure and environment, for example a symmetric core in low shear.
- One embedding gives a single retrieval, with no hand-set trade-off.

**Cons.**
- New training runs: 3 seeds per variant, about 1 GPU hour each, under the RAM-safe queue.
- A new pre-registered selection rule and new pinned checkpoints are needed.
- The current frozen configuration and its rehearsal would be superseded.
- b2 makes analogs match the environment by construction, so the environment-only baseline becomes essential to
  show the images still add something.
- b1 loses some interpretability: an analog may look different but share the environment.

**Effort.** About 4–6 days, plus overnight training queues.
- Data and loaders: 1 day.
- Training code and tests: 1 day.
- Queue runs: 2 nights.
- Report: 1 day.

## 4. Recommendation

**Start with (a), alongside an environment-only "SHIPS-lite" baseline.**
- (a) needs no training and can be tested against w = 0 with paired storm-bootstrap CIs. It answers the key
  question directly: does environment help the analogs on intensifying and RI windows?
- The environment-only baseline is the bar both designs must clear. If environment alone beats image analogs,
  the paper's story changes.
- Move to (b) only if (a) shows a gain beyond noise that is limited by the image retrieval itself (for example,
  too few environmentally matched analogs in the top N).
- **Ocean heat content.** Use climatological COHC in the main environment set: it is the only option that drops
  neither training years nor test windows.
  - Real-time NOHC is a validation-only sensitivity, and the paper should state that 2025 lacks it.
  - SOHC (2020–2025) becomes an option only if training is restricted to 2020–2022.

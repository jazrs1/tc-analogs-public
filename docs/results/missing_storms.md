# Why Otis is missing, and which other 2017–2025 hurricanes are not in the data

Audit run 2026-11-12 with `scripts/audit_missing_storms.py`, with output in `missing_storms.csv` and
`missing_storms.json`. Nothing was changed: no storm list, split, window or exclusion file was modified.

**What was read.**
- Storm-list and split files.
- HURDAT2 records of storms not excluded by design.
- Train and validation window files, crop manifests and GOES-17 quality flags.
- For the 2024–2025 test storms, only their IDs (split membership). No test window, image or label was read,
  so the in-split check below covers train and validation only.

**Storms excluded by design.** Their HURDAT2 records are never parsed: they are skipped on their header line. Their
peak intensity is therefore "not read".

## Otis (EP182023)

Otis is excluded at the first step, the storm list (`scripts/analog_storms.py`), by design.
- **Otis is on the exclusion list** (`hurdat2.sealed_ids()`, storms held out for separate work). The storm-list builder skips every
  excluded ID on its header line, so Otis never reaches the coverage probe, cropping, window building or filters.
- **No later step could have processed it.** It has no crop directory under `<processed>`, no `storm_windows`
  files, and no entry in `configs/analog_storms.csv` or `configs/analog_splits.json`. `hurdat2.parse_storm` and
  the crop pipeline also refuse excluded IDs.
- **Jova is excluded the same way.** Jova (EP112023) is the other 2023 storm on the exclusion list, so validation lacks both.

The earlier note in `pdal_v3.md` ("not in the analog dataset") is now explained: this exclusion was inherited from
hurricane-intensity.

## Hurricanes not in the data

These are 2017–2025 storms with a hurricane-status (HU) record in HURDAT2 that have no ID in any split, or no
filtered window. No storm was dropped by a code bug.

**Excluded by design at the storm list.** Their records were not read.

| Storm | Reason |
|---|---|
| Jova EP112023, Otis EP182023 | excluded by design (held out for separate work) |
| Erick EP052025, Flossie EP062025, Kiko EP112025, Priscilla EP162025 | excluded by design (held out for separate work) |
| Octave EP152025, Raymond EP172025 | excluded by design (held out for separate work) |
| AL042025, AL052025, AL072025, AL082025, AL092025, AL132025 (Dexter, Erin, Gabrielle, Humberto, Imelda, Melissa) | spent 2025 test storms of hurricane-intensity (`SPENT_2025`). |

**Out of scope: Central Pacific IDs.** Only AL and EP IDs are listed.

| Storm | Peak (kt) |
|---|---|
| Walaka CP012018 | 140 |
| Hone CP012024 | 75 |
| Iona CP012025 | 115 |

**Dropped by the coverage probe: viewing angle.** These are East Pacific storms of 2018, before GOES-17 was
operational at 137°W, so they could only be seen from GOES-16 at 75.2°W. The rule: usable only if at least half the
fixes have a viewing zenith angle ≤ 70°.

| Storm | Peak (kt) | Median viewing angle | Fixes ≤ 70° |
|---|---|---|---|
| Hector EP102018 | 135 | 70.2° | 49% (just under the 50% rule) |
| Lane EP142018 | 140 | 80.0° | 31% |
| Miriam EP152018 | 85 | 73.3° | 40% |

**In the train split, but no window survives.** These are all East Pacific GOES-17 storms (2019–2022).

| Storm | Peak (kt) | Frames excluded (DQF 4) | Windows if they were kept |
|---|---|---|---|
| Alvin EP012019 | 65 | 5 | 3 |
| Barbara EP022019 | 135 | 8 | 36 |
| Erick EP062019 | 115 | 24 | 50 |
| Flossie EP072019 | 70 | 20 | 46 |
| Nora EP142021 | 75 | 13 | 24 |
| Rick EP172021 | 90 | 4 | 14 |
| Roslyn EP192022 | 115 | 2 | 16 |

Every validation hurricane keeps at least one window.

## What the GOES-17 cooling filter costs: by design, but probably more than intended

- **Why whole storms disappear.** A window needs every 3-hourly frame from t−6 h to t+24 h (11 frames), although
  the model sees only the 3 frames up to t and the label at t+24 h. The nightly GOES-17 loop-heat-pipe gaps
  (`scripts/goes17_dqf_filter.py`) remove every window of the seven storms above that would pass the filters.
- **The excluded frames are genuinely defective.** Of the 132 GOES-17 frames in
  `configs/analog_excluded_crops.txt`:
  - 118 are excluded for DQF 4 (focal-plane temperature exceeded). In 117 of these, more than 50% of the finite
    pixels are flagged; the median is 100%.
  - 5 are excluded for DQF 1/2.
  - 9 are NaN-frame entries (checked: each has NaN pixels).

  The filter works as written: it removes bad frames, not marginal ones.
- **Cost of the post-t frame requirement, all causes.** Requiring every frame up to t+24 h, although the model
  reads only t−6 h, t−3 h and t, removes 477 training windows. That is 7.3% of those that would exist if only the
  input frames were required (`missing_storms.json`, `post_t_requirement`). The 11-frame requirement is kept
  (decided 2026-11-12).
- **Cost of the GOES-17 exclusions.** In the 25 train storms with GOES-17 exclusions, 312 filtered windows remain. Keeping the excluded frames
  would give 669, so 357 windows are lost (5.9% of the 6,091 train windows), including three hurricanes of
  115 kt or more. No validation storm is affected (2023 is GOES-18).
- **Possible change, your decision.** Windows could be allowed whose only missing frames lie strictly between t
  and t+24 h, because the model never reads those frames. That could recover many of these windows (not
  counted) with no defective frame used.
  - It changes the training data, so it means retraining, and the pinned checkpoints would no longer apply.
  - Nothing has been changed.

## The status filter at t+24 h (decided 2026-11-12)

**Decision:** keep the code. TS/HU status is required at the start frame only, the anchor time t; land is checked
at t and t+24 h. Docs, configs and the paper now say so. A sensitivity row, "t+24 h tropical filter (evaluation
and retrieval database)", is reported with no retraining.

Windows whose storm is not TS or HU at t+24 h (TD, LO, EX, …):

| Set | Windows | Not TS/HU at t+24 h |
|---|---|---|
| Train | 6,091 | 681 (11%) |
| Validation, all filtered | 1,431 | 144 |
| Validation, eval-eligible | 568 | 74 (13%; 19 storms; mean ΔI24 −11.8 kt) |

Effect on the validation comparison, with the same checkpoints and no retraining
(`tc_analogs.v3_status_check`):

| Case | Windows (storms, RI) | PDAL ΔI24 MAE (kt) | MSE (kt) | PDAL − MSE (kt) | PDAL − frozen (kt) |
|---|---|---|---|---|---|
| As built | 568 (31, 40) | 10.30 | 11.63 | −1.33 [−1.98, −0.74] | −1.14 [−1.86, −0.46] |
| Status filter at t+24 h on the eval windows | 494 (30, 40) | 10.55 | 11.48 | −0.93 [−1.56, −0.30] | −0.78 [−1.52, −0.08] |
| Status filter at t+24 h on the eval windows and the retrieval database | 494 (30, 40) | 10.43 | 11.48 | −1.05 [−1.55, −0.58] | −1.24 [−1.93, −0.48] |

- **The direction holds; the margin over MSE shrinks.** The removed windows are decay into a depression or remnant
  low, where analogs do well. No RI window is affected.
- **Applying it to training means retraining.** It would rebuild the training windows and retrain, voiding the pinned
  checkpoints. This table does not estimate that.

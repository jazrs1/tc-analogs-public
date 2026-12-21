# tc-analogs: analog retrieval vs. direct regression for satellite-based TC intensity change

Does retrieving similar past storms ("analogs") from a learned embedding of GOES infrared imagery forecast 24 h
tropical cyclone intensity change better than asking the same network to regress it directly? This repository holds
the code, the pre-registered rules and the results of that study, including a single, pre-committed test run on the
2024–2025 seasons.

- Technical report (not peer-reviewed): [`report/tc_analogs_report.pdf`](report/tc_analogs_report.pdf)
- Test results: [`docs/results/test_results.md`](docs/results/test_results.md)
- Leave-one-season-out verification: [`docs/results/verify_v1.md`](docs/results/verify_v1.md)

Author: John Azer. MIT license.

## Headline results

**Test set (2024–2025, one run, 530 windows from 43 storms; pre-committed in
[`test_plan.md`](docs/results/test_plan.md)).** Paired 95% storm bootstrap; pass = whole CI below zero.

| Rule | Comparison (first − second) | First | Second | Difference [95% CI] | Verdict |
|---|---|---|---|---|---|
| Primary | MSE features + kNN − the same network's regression head, ΔI24 MAE (kt) | 13.47 | 14.97 | −1.50 [−2.29, −0.78] | **PASS** |
| Secondary | PDAL + kNN − arm E (single-frame ResNet-18, L1), nowcast MAE (kt) | 8.08 | 7.79 | +0.29 [−0.41, +1.01] | **FAIL** |

**Leave-one-season-out, 2017–2023 (3,134 windows, 217 storms; pre-committed in
[`verify_rule.md`](docs/results/verify_rule.md)).**

| # | Comparison | Difference [95% CI] | Seasons won | Verdict |
|---|---|---|---|---|
| 1 | MSE features + kNN − MSE head, ΔI24 MAE (kt) | −1.74 [−2.21, −1.29] | 7 of 7 | PASS |
| 2 | PDAL + kNN − arm E, nowcast MAE (kt) | −0.68 [−1.20, −0.18] | 3 of 7 | PASS (narrow) |
| 3 | Analog vs quantile SHIPS-IR 80% interval, \|coverage − 0.80\| | −0.024 [−0.065, +0.019] | 5 of 7 | FAIL |

So: retrieving neighbours from a regression network's own features beats that network's regression head on 24 h
intensity change on 2023, in every out-of-season fold, and on the unseen 2024–2025 test years. The nowcast result
did not hold on the test years.

**The primary test result is driven by the East Pacific:** −2.09 kt [−3.15, −1.16] there, against −0.58 kt
[−1.58, +0.34] in the Atlantic, where the CI crosses zero. These by-basin numbers are descriptive, not pre-registered
([`test_results_by_basin.md`](docs/results/test_results_by_basin.md)).

**Baselines on the test set (descriptive).** ΔI24 MAE on the 512 windows with complete SHIPS predictors: SHIPS-IR GBT
11.72 kt, SHIPS-IR + analogs 11.87, PDAL + kNN 13.29, persistence 15.97. NHC's official forecast (OFCL, an upper
reference, 523 windows): 8.34 kt. "SHIPS-IR" here means gradient-boosted trees trained for this study on SHIPS
developmental predictors and the best-track current intensity. It is not the operational SHIPS forecast.

## Negative results

- **Analogs add no skill beyond SHIPS-IR.** Adding analog products to a SHIPS-IR gradient-boosted model did not help
  out of season (−0.10 kt [−0.41, +0.20], LOSO) or on the test years (11.87 vs 11.72 kt). On the test years
  SHIPS-IR has lower ΔI24 MAE than every image-only arm (point estimates; no paired CI was computed).
- **PDAL vs MSE features for retrieval: no resolved difference on validation, a small PDAL advantage on test.** On
  2023 validation PDAL − MSE features was −0.21 kt [−0.55, +0.14]; on the test years it was −0.39 kt [−0.69, −0.09],
  which is descriptive, not a pre-registered comparison. The two were not compared directly in leave-one-season-out.
- **Probabilistic analogs** do not beat quantile SHIPS-IR on CRPS (LOSO +0.147 [−0.068, +0.366]), and the analog
  80% interval is not shown to be better calibrated (comparison 3 above).
- **Longer history and longer leads:** adding 24 h-history analogs to SHIPS-IR does not help (−0.24 kt [−0.87, +0.47]); adding
  analogs to SHIPS-IR at 72 h passed only marginally on 2023 (−0.67 [−1.362, −0.003]) and was not tested out of
  season ([`explore_v1.md`](docs/results/explore_v1.md)).
- Re-ranking analogs by environment helped on 2023 under a pre-committed rule (−0.34 kt [−0.56, −0.15]) but has not
  been tested out of season or on the test years.

## Limitations

- **RI shrinkage.** Averaging neighbours pulls forecasts toward the mean: on the 44 rapid-intensification test
  windows (ΔI24 ≥ 30 kt) the retrieval arms err by 27–30 kt, worse than the regression head (23.2 kt).
- **2023 tuning inflation.** 2023 was the validation season for every design choice. Early gains from adding analogs
  to SHIPS-IR were 2023-only and vanished under leave-one-season-out; this was caught by
  pre-registering LOSO and test rules before running them. Results reported on 2023 alone are descriptive.
- **Basin balance.** The primary test result is driven by the East Pacific and is not resolved for the Atlantic alone
  (numbers under the headline results).
- **Eleven of the 43 test storms were not new to the author.** Beryl, Debby, Helene, Kirk, Milton and Rafael (2024)
  were used to train or develop the earlier single-frame model whose recipe arm E reuses, and Ernesto, Francine, Isaac,
  Leslie and Oscar (2024) were training storms in a later experiment with it. No network here was trained on any of
  them, but arm E's recipe was settled with the first six in view, which can only favor arm E.
- One training seed per LOSO fold; small test set (43 storms); satellite imagery only, no environment in the image
  arms.

## Data sources

| Source | Use |
|---|---|
| GOES-16/17/18/19 ABI band 13 (10.3 µm), NOAA Open Data on AWS (`noaa-goes16` … `noaa-goes19`) | Storm-centred 224 × 224 brightness-temperature crops every 3 h |
| HURDAT2 (NHC best track, Atlantic and NE/NC Pacific) | Storm tracks, intensity labels, status |
| SHIPS developmental data (CIRA, `lsdiag{a,e}_1982_2025_sat_ts_7day.txt`) | Environment predictors and IR00 items for the SHIPS-IR baselines (lead 0 only) |
| NHC ATCF a-decks (`https://ftp.nhc.noaa.gov/atcf/`) | OFCL forecasts, reference only |

304 storms (Atlantic and East Pacific, 2017–2025): 221 train (2017–2022), 34 validation (2023), 49 test (2024–2025),
in [`configs/analog_splits.json`](configs/analog_splits.json). Storms excluded by design are listed in
[`docs/results/missing_storms.md`](docs/results/missing_storms.md).

## Setup

Python 3.13 and an NVIDIA GPU (CUDA 12.8). Developed and run on Windows. The tests also
pass on Linux without a GPU (torch 2.11.0 from PyPI); training there is untested, and the queue scripts need Windows. The GOES crop pipeline, HURDAT2 parser and base dataset
come from the public [hurricane-intensity](https://github.com/jazrs1/hurricane-intensity) repository, cloned next to
this one at the commit used for the study:

```
git clone https://github.com/jazrs1/hurricane-intensity ../hurricane-intensity
git -C ../hurricane-intensity checkout 3e8d03803b574cb45c2c878c34654fdd42e655b2
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt        # .venv/bin/python on Linux
.venv/Scripts/python -m pip install --no-deps -e ../hurricane-intensity
.venv/Scripts/python -m pip install --no-deps -e .
```

### Paths

No data is in this repository. [`configs/paths.yaml`](configs/paths.yaml) says where data is read and written;
relative paths resolve against this repo's root, and the defaults assume the sibling `../hurricane-intensity`
checkout. Edit it, or set `TC_ANALOGS_PATHS` to your own copy. Outputs go to `data/exports/` (gitignored).

## Rebuilding the data

```
python scripts/analog_storms.py          # storm list from HURDAT2 (2017–2025, AL + EP) and GOES coverage probe
python scripts/expand_analog.py          # 3-hourly band-13 crops from AWS
python scripts/goes17_dqf_filter.py      # GOES-17 loop-heat-pipe quality filter -> configs/analog_excluded_crops.txt
python scripts/build_storm_windows.py    # per-storm windows: <ID>.npy brightness temperature, <ID>.csv labels
python scripts/make_analog_splits.py     # train / val / test split by season
```

Download the two SHIPS files into `<scratch>/ships/`; a-decks are fetched by `scripts/fetch_test_adecks.py` and
`tc_analogs.ofcl`.

## Running

Each study has a queue script (one job at a time, BelowNormal priority, resumable) and a report module:

| Study | Run | Rule / result |
|---|---|---|
| PDAL encoders, MSE regression network, arm E | `scripts/run_v1_queue.py`, `run_v2_queue.py`, `run_v2b_queue.py`, `run_v3_queue.py` | `pdal_v1–v3.md`, `frozen_config.md` |
| MSE features + kNN | `python -m tc_analogs.v3_mse_knn` | `pdal_v3.md` |
| SHIPS environment and SHIPS-IR baselines | `python -m tc_analogs.env_v0`, `env_v1`; LOSO `scripts/run_env_v2_queue.py` | `env_v*_rule.md`, `env_analogs_v*.md` |
| Exploration (history, longer leads, probabilistic) | `tc_analogs.explore_v1.main()` | `explore_rules.md`, `explore_v1.md` |
| LOSO verification | `scripts/run_verify_queue.py` | `verify_rule.md`, `verify_v1.md` |
| Final run | `python -m tc_analogs.final_run` (validation rehearsal); `--preflight`; `--split test --final-test-run` (once) | `test_plan.md`, `test_results.md` |

The pinned checkpoints and their SHA-256 hashes are listed in [`configs/final_config.yaml`](configs/final_config.yaml)
and `test_plan.md`. The test run refuses to run again: its results are committed.

### Tests

```
.venv/Scripts/python -m pytest -q
```

The tests use synthetic data only (87 tests).

## Notes on the documents

- The rule files (`*_rule.md`, `explore_rules.md`, `test_plan.md`) were committed before the runs they govern and
  are included unchanged. A few cite internal review notes under `docs/review/`, which are not part of this
  repository.
- This repository is a clean copy of the study's working repository, without its history. Outside the rule files a
  few passages were reworded for publication: the reason given for storms excluded by design
  (`missing_storms.{md,csv,json}` and the storm-list scripts), the heading of the decisions list in
  `frozen_config.md`, a few docstrings and messages, the HURDAT2 guard in `tests/test_final_preflight.py`, and
  `requirements.txt` (a dependency used only by unrelated work removed). No result was changed.
- Arm E is the single-frame ResNet-18 recipe from hurricane-intensity, retrained on this study's train split.

## Reference

The PDAL loss (`src/tc_analogs/pdal.py`) is one comparison arm, implemented from:

F. I. Celik, A. Korkmaz, M. Ozdag, "PDAL: A Geometry-Preserving Loss for CNN-Based Location Recognition,"
IGARSS 2026.

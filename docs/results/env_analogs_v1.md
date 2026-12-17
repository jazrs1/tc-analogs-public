# Environment-aware analogs, version 1: do image analogs add value beyond environment and SHIPS IR?

**Branch `feature/env-analogs`, 2026-11-12.**
- **Scope.** Validation only: the 2024–2025 test years are refused by the parser and were never read. No image
  network was trained.
- **Code.** `tc_analogs.env_v1` (analysis), `tc_analogs.env_v1_report` (tables) and `tc_analogs.environment`
  (SHIPS parser, now with IR).
- **Reading rule.** `env_v1_rule.md`, committed before any v1 result was computed (commit 0373e43).

## What was added

- **SHIPS-IR predictors.** 16 SHIPS GOES IR predictors from the **IR00** record, which describes the image at t = 0.
  The image time (item 1) is 0 for every 2023 case.
  - Items 2–5: mean and standard deviation of brightness temperature at r = 0–200 km and 100–300 km
    (ir_bt_mean_0_200, ir_bt_sd_0_200, ir_bt_mean_100_300, ir_bt_sd_100_300).
  - Items 6–11: percentage of area at r = 50–200 km colder than −10, −20, −30, −40, −50 and −60 °C
    (ir_pct_lt_m10 … ir_pct_lt_m60).
  - Items 12–14: maximum and mean brightness temperature at 0–30 km, and the radius of the maximum
    (ir_bt_max_0_30, ir_bt_mean_0_30, ir_r_bt_max).
  - Items 15–17: minimum and mean brightness temperature at 20–120 km, and the radius of the minimum
    (ir_bt_min_20_120, ir_bt_mean_20_120, ir_r_bt_min).
  - Not used: items 18–20 (size inputs), IRM1 and IRM3 (1.5 h and 3 h before t), PC00 and IRXX.
  - Leakage test (`tests/test_environment.py`): a synthetic case whose IRM1, IRM3 and PC00 lines hold a sentinel
    never yields it. The lead-0-only test for the environment fields is unchanged.
- **Analog products as GBT inputs.** Analog ΔI24, analog P(RI), analog nowcast, and the mean image distance to the
  top 50.
  - Sources: environment-re-ranked PDAL analogs (k = 50, w = 0.25), and MSE-feature analogs (k = 50, image distance
    only), 3 seeds each.
  - **Training windows: leave-storm-out**, so the window's own storm is never a neighbour. This is asserted in the
    code and tested in `tests/test_env_v1.py`. Validation windows retrieve from train.
- **Tuning.** Every GBT (regressor and RI classifier) is tuned by grouped-by-storm 5-fold CV on the 2,535 train rows.
  - Grid: learning rate {0.03, 0.1} × leaf nodes {15, 31} × iterations {150, 400}; the same grid for every arm.
  - Regressor scored by MAE, classifier by Brier.
  - Most arms picked the grid's smallest learning rate and fewest iterations (settings listed below), so the grid
    may be bounded on that side.

**Evaluation set.** 546 of the 568 validation eval windows, identical for every arm: complete environment, SHIPS IR
and 12 h history; 2 were dropped for missing IR only. Subgroups: intensifying 155, storm age under 48 h 120, RI 37.

## Verdict (rule in `env_v1_rule.md`)

**Primary comparison: SHIPS-IR + analogs (PDAL-rr) against SHIPS-IR GBT.** ΔI24 MAE is 9.37 against 9.72 kt, a
difference of **−0.35 kt, CI [−0.93, +0.25]**.
- The CI includes zero, so **"images add value" is not claimed**.
- Once the gradient-boosted model has the environment and SHIPS's own IR summary predictors, adding the learned
  image analogs does not improve 24 h intensity-change error beyond storm-sampling noise on 31 validation storms.

**Secondary comparisons** (4 comparisons in total; read with that multiplicity):

| Comparison | ΔI24 MAE difference (kt) | Meets the rule? |
|---|---|---|
| env + analogs (PDAL-rr) − env GBT | −0.60 [−1.14, −0.02] | yes, narrowly (upper bound −0.02) |
| env + analogs (MSE) − env GBT | −0.51 [−1.13, +0.08] | no |
| SHIPS-IR + analogs (MSE) − SHIPS-IR GBT | −0.09 [−0.79, +0.64] | no |

**Reading.**
- **Image analogs carry information that environment alone lacks.** env + PDAL-rr analogs beats env GBT. But most of
  that information is already in SHIPS's hand-crafted IR predictors: once they are in, the gain shrinks to −0.35 kt
  and is no longer resolved.
- **SHIPS IR is the stronger no-image baseline.** It beats env GBT by 0.32 kt (9.72 against 10.04).
- **The re-ranked analogs alone (9.69 kt) are as good as SHIPS-IR GBT** (−0.04 [−0.80, +0.99]). They are worse on
  RI cases (+2.6 kt, CI [+0.8, +4.5]), but better on RI ranking (AUC 0.904 against 0.887, not resolved).
- **Subgroups.** No combined arm improves intensifying, under-48 h, Brier or AUC beyond noise against its
  counterpart. The one exception is env + MSE analogs on RI cases (CI [−6.1, −0.3]), which is secondary and outside
  the rule's metric.
- **When analogs are included, the GBTs rely on the analog ΔI24.** Shuffling it raises MAE by 2.3–3.4 kt. The
  other analog inputs matter little: P(RI) 0.09–0.16, nowcast 0.05–0.27, mean distance about 0.05 kt. Its role
  overlaps with the IR and environment predictors, which is why the net gain is small.

**Caveats.**
- **Validation only:** 31 storms, 37 RI windows.
- **Best-track information:** every GBT gets best-track I_t and the 12 h trend, and SHIPS t = 0 values come from
  analyses at the best-track position. Both favour the no-image arms over a real-time image-only method.
- **Seeds:** the analog arms average 3 seeds (3 fitted GBTs); the no-image arms have one fit each.

## Full tables

Generated by `python -m tc_analogs.env_v1_report` from `<exports>/env_v1/results.json`.

Validation eval windows: 546 of 568 (complete environment, SHIPS IR and 12 h history; 2 dropped for missing IR only). Train rows: 2535. Subgroups: {'all': 546, 'intensifying': 155, 'young': 120, 'ri': 37}.

| Arm | ΔI24 MAE | Intensifying | < 48 h | RI cases | RI Brier | ROC-AUC |
|---|---|---|---|---|---|---|
| Persistence | 12.87 [10.14, 15.76] | 21.87 [17.68, 26.03] | 16.92 [10.87, 23.23] | 44.6 [39.6, 49.5] | 0.0678 [0.0321, 0.1071] | 0.500 [0.500, 0.500] |
| env GBT | 10.04 [8.38, 12.03] | 14.60 [11.54, 17.62] | 11.79 [8.24, 15.45] | 30.0 [25.2, 33.9] | 0.0487 [0.0259, 0.0727] | 0.868 [0.771, 0.950] |
| SHIPS-IR GBT | 9.72 [8.20, 11.34] | 14.17 [11.42, 16.98] | 11.11 [8.08, 14.39] | 27.5 [21.9, 32.1] | 0.0472 [0.0256, 0.0705] | 0.887 [0.806, 0.963] |
| env + analogs (PDAL-rr) | 9.45 [7.63, 11.47] | 14.38 [11.63, 17.15] | 11.06 [7.86, 14.60] | 28.4 [23.3, 32.3] | 0.0481 [0.0257, 0.0762] | 0.897 [0.809, 0.969] |
| env + analogs (MSE) | 9.53 [7.62, 11.60] | 14.34 [11.70, 17.13] | 10.83 [7.60, 14.31] | 27.0 [22.4, 30.8] | 0.0501 [0.0272, 0.0786] | 0.874 [0.783, 0.950] |
| SHIPS-IR + analogs (PDAL-rr) | 9.37 [7.68, 11.16] | 14.40 [11.69, 17.09] | 10.88 [7.70, 14.26] | 27.4 [22.5, 31.1] | 0.0476 [0.0258, 0.0737] | 0.905 [0.828, 0.968] |
| SHIPS-IR + analogs (MSE) | 9.63 [7.81, 11.60] | 14.52 [11.94, 17.25] | 10.75 [7.68, 14.13] | 26.3 [21.6, 30.3] | 0.0495 [0.0269, 0.0773] | 0.892 [0.817, 0.955] |
| Env-re-ranked PDAL analogs alone | 9.69 [7.73, 11.59] | 14.46 [11.29, 17.67] | 11.34 [7.95, 15.16] | 30.4 [25.5, 34.2] | 0.0495 [0.0266, 0.0766] | 0.904 [0.828, 0.967] |

Combined arm − no-image counterpart (paired 95% storm-bootstrap CI; bold = excludes zero):

| Comparison | Δ ΔI24 MAE (point) | ΔI24 MAE | Intensifying | < 48 h | RI cases | RI Brier | ROC-AUC |
|---|---|---|---|---|---|---|---|
| env + analogs (PDAL-rr) − env GBT | -0.60 | **[-1.14, -0.02]** | [-1.36, +1.26] | [-1.87, +0.40] | [-3.8, +0.4] | [-0.0091, +0.0095] | [-0.003, +0.080] |
| env + analogs (MSE) − env GBT | -0.51 | [-1.13, +0.08] | [-1.75, +1.32] | [-2.36, +0.28] | **[-6.1, -0.3]** | [-0.0069, +0.0119] | [-0.021, +0.055] |
| SHIPS-IR + analogs (PDAL-rr) − SHIPS-IR GBT | -0.35 | [-0.93, +0.25] | [-0.95, +1.46] | [-1.08, +0.63] | [-2.5, +1.6] | [-0.0070, +0.0088] | [-0.008, +0.047] |
| SHIPS-IR + analogs (MSE) − SHIPS-IR GBT | -0.09 | [-0.79, +0.64] | [-0.96, +1.67] | [-1.54, +0.77] | [-4.1, +1.5] | [-0.0068, +0.0120] | [-0.021, +0.037] |
| Env-re-ranked PDAL analogs alone − SHIPS-IR GBT | -0.04 | [-0.80, +0.99] | [-1.01, +1.57] | [-0.64, +1.27] | **[+0.8, +4.5]** | [-0.0059, +0.0123] | [-0.016, +0.055] |
| Env-re-ranked PDAL analogs alone − env GBT | -0.36 | [-1.07, +0.44] | [-1.20, +1.16] | [-1.66, +0.81] | [-2.0, +2.0] | [-0.0067, +0.0086] | [-0.004, +0.096] |

Permutation importance of the analog inputs on validation (increase in ΔI24 MAE, kt, when the input is shuffled; mean of 3 seeds × 20 repeats):

| Arm | analog_dI24 | analog_p_ri | analog_I_t | analog_mean_dist |
|---|---|---|---|---|
| env + analogs (PDAL-rr) | +3.276 | +0.123 | +0.045 | +0.056 |
| env + analogs (MSE) | +2.282 | +0.160 | +0.214 | +0.075 |
| SHIPS-IR + analogs (PDAL-rr) | +3.374 | +0.088 | +0.071 | +0.049 |
| SHIPS-IR + analogs (MSE) | +2.283 | +0.129 | +0.272 | +0.049 |

Tuned GBT settings (grouped-by-storm 5-fold CV on train):

- env GBT: reg {'learning_rate': 0.03, 'max_iter': 150, 'max_leaf_nodes': 15}, clf {'learning_rate': 0.03, 'max_iter': 150, 'max_leaf_nodes': 15}
- env + analogs (PDAL-rr): reg {'learning_rate': 0.03, 'max_iter': 150, 'max_leaf_nodes': 15}, clf {'learning_rate': 0.03, 'max_iter': 150, 'max_leaf_nodes': 15}; reg {'learning_rate': 0.03, 'max_iter': 150, 'max_leaf_nodes': 15}, clf {'learning_rate': 0.03, 'max_iter': 150, 'max_leaf_nodes': 15}; reg {'learning_rate': 0.03, 'max_iter': 150, 'max_leaf_nodes': 15}, clf {'learning_rate': 0.03, 'max_iter': 150, 'max_leaf_nodes': 15}
- env + analogs (MSE): reg {'learning_rate': 0.03, 'max_iter': 150, 'max_leaf_nodes': 15}, clf {'learning_rate': 0.03, 'max_iter': 150, 'max_leaf_nodes': 15}; reg {'learning_rate': 0.03, 'max_iter': 150, 'max_leaf_nodes': 15}, clf {'learning_rate': 0.03, 'max_iter': 150, 'max_leaf_nodes': 15}; reg {'learning_rate': 0.03, 'max_iter': 150, 'max_leaf_nodes': 15}, clf {'learning_rate': 0.03, 'max_iter': 150, 'max_leaf_nodes': 15}
- SHIPS-IR GBT: reg {'learning_rate': 0.03, 'max_iter': 400, 'max_leaf_nodes': 15}, clf {'learning_rate': 0.03, 'max_iter': 150, 'max_leaf_nodes': 31}
- SHIPS-IR + analogs (PDAL-rr): reg {'learning_rate': 0.03, 'max_iter': 400, 'max_leaf_nodes': 15}, clf {'learning_rate': 0.03, 'max_iter': 150, 'max_leaf_nodes': 15}; reg {'learning_rate': 0.03, 'max_iter': 150, 'max_leaf_nodes': 15}, clf {'learning_rate': 0.03, 'max_iter': 150, 'max_leaf_nodes': 15}; reg {'learning_rate': 0.03, 'max_iter': 400, 'max_leaf_nodes': 15}, clf {'learning_rate': 0.03, 'max_iter': 150, 'max_leaf_nodes': 15}
- SHIPS-IR + analogs (MSE): reg {'learning_rate': 0.03, 'max_iter': 400, 'max_leaf_nodes': 15}, clf {'learning_rate': 0.03, 'max_iter': 150, 'max_leaf_nodes': 15}; reg {'learning_rate': 0.03, 'max_iter': 400, 'max_leaf_nodes': 15}, clf {'learning_rate': 0.03, 'max_iter': 150, 'max_leaf_nodes': 31}; reg {'learning_rate': 0.03, 'max_iter': 150, 'max_leaf_nodes': 15}, clf {'learning_rate': 0.03, 'max_iter': 150, 'max_leaf_nodes': 15}

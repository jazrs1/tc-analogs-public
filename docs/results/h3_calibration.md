# H3: is the analog RI fraction a calibrated RI probability?

**Validation only.** Computed 2026-11-12 with `tc_analogs.v3_calibration`, with no training. Inputs are the frozen
configuration's pinned checkpoints and the 568 eval-eligible 2023 windows (31 storms, 40 RI). The 2024–2025 test
split was not read.

**H3** (wording fixed 2026-11-12): *"the fraction of analogs that underwent RI is a calibrated RI probability."*

**Verdict: partly supported.**
- **Near-calibrated, and better than regression beyond noise.** Where forecasts are common (p ≤ 0.4), the
  analog fraction is near-calibrated. Its reliability term is better than the regression RI head's, and the
  paired difference excludes zero.
- **It under-forecasts RI.** The mean forecast is 0.051 against an observed rate of 0.070. Most of the gap is in
  the 0.1–0.2 range, where RI happened about twice as often as forecast.
- **Above 0.4 it is untested.** About 1% of forecasts exceed 0.4.

## Method

- **Forecast tested.** The frozen product: the inverse-distance-weighted share of the k = 50 analogs (one per
  storm) with ΔI24 ≥ 30 kt.
- **Sensitivity row.** The unweighted fraction of the same 50 analogs, since H3 says "fraction". It is
  indistinguishable from the weighted share (all paired differences include zero).
- **References.**
  - The tuned MSE network's RI head: learned, but not analog-based.
  - Untrained ImageNet features with kNN (k = 20, IDW): analog-based, but without PDAL.
- **Brier decomposition** (Murphy, 1973), over 10 equal-width bins: Brier = reliability − resolution + uncertainty.
  - Uncertainty uses the sample RI rate, 40/568 = 0.070.
  - The binning leaves a small residual, the within-bin terms, of −0.001 for every arm.
- **ECE.** Bin-weighted |mean forecast − observed frequency| over 10 equal-width bins, with 10 equal-count bins as
  a sensitivity.
- **Calibrated null.** This gives the ECE that a perfectly calibrated forecaster would show from sampling alone.
  - Outcomes are redrawn 1,000 times as Bernoulli(p), with each window independent (Bröcker and Smith, 2007).
  - Windows within a storm are correlated, so this null is too narrow, and its tail probability overstates the
    evidence against calibration.
- **Uncertainty.** Values are the 3-seed mean. Brackets are 95% storm-bootstrap CIs (1,000 resamples of whole
  storms, seed 0), and differences are paired.

## Results

Each arm's values, on 568 windows (training RI rate 0.091, validation rate 0.070):

| Arm | Brier | Reliability (lower is better) | Resolution (higher is better) | ECE | ECE, equal-count bins | Mean forecast |
|---|---|---|---|---|---|---|
| **PDAL analogs (frozen product)** | 0.0555 [0.030, 0.083] | 0.0032 [0.0018, 0.0116] | **0.0122** [0.0051, 0.0255] | 0.030 ± 0.001 [0.019, 0.057] | 0.027 | 0.051 |
| PDAL analogs, unweighted fraction | 0.0555 | 0.0031 | 0.0119 | 0.030 | 0.028 | 0.051 |
| MSE regression RI head | 0.0598 [0.034, 0.089] | 0.0069 [0.0046, 0.0183] | 0.0114 [0.0050, 0.0261] | 0.041 ± 0.004 [0.022, 0.075] | 0.039 | 0.056 |
| Frozen ImageNet + kNN | 0.0566 [0.033, 0.082] | **0.0014** [0.0007, 0.0064] | 0.0089 [0.0029, 0.0189] | **0.024** [0.014, 0.053] | 0.034 | 0.093 |

How each arm compares with the calibrated null, and where its forecasts fall:

| Arm | ECE, calibrated null: mean / 95th pct | Share of null ECEs ≥ observed (per seed) | Share p > 0.3 / > 0.5 | Max p |
|---|---|---|---|---|
| **PDAL analogs (frozen product)** | 0.015 / 0.024 | 0.004–0.005 | 0.034 / 0.002 | 0.51 |
| PDAL analogs, unweighted fraction | 0.015 / 0.024 | 0.002–0.008 | 0.030 / 0.001 | 0.50 |
| MSE regression RI head | 0.017 / 0.025 | 0.000–0.002 | 0.059 / 0.033 | 0.74 |
| Frozen ImageNet + kNN | 0.020 / 0.031 | 0.25 | 0.049 / 0.002 | 0.51 |

Paired differences, PDAL − reference:

| Reference | ECE | Reliability | Resolution | Brier | Mean forecast − observed rate |
|---|---|---|---|---|---|
| MSE RI head | −0.011 [−0.022, +0.001] | **−0.0037 [−0.0100, −0.0009]** | +0.0008 [−0.0054, +0.0041] | −0.0043 [−0.0100, +0.0004] | [−0.015, +0.003] |
| Frozen ImageNet + kNN | +0.006 [−0.029, +0.036] | +0.0018 [−0.0025, +0.0085] | +0.0033 [−0.0030, +0.0118] | −0.0011 [−0.0056, +0.0046] | **[−0.048, −0.034]** |

PDAL reliability diagram (seeds pooled; windows per run). The calibrated band is the 5–95% range of the observed
frequency for a calibrated forecaster, drawn with one outcome per window shared by the three seeds:

| Forecast bin | Windows | Mean forecast | Observed RI frequency | Calibrated band |
|---|---|---|---|---|
| 0.0–0.1 | 470.7 | 0.017 | 0.022 | [0.013, 0.033] |
| 0.1–0.2 | 53.0 | 0.146 | **0.296** | [0.082, 0.195] |
| 0.2–0.3 | 25.0 | 0.246 | 0.267 | [0.120, 0.307] |
| 0.3–0.4 | 13.3 | 0.338 | 0.425 | [0.150, 0.450] |
| 0.4–0.5 | 4.7 | 0.447 | 0.357 | [0.071, 0.643] |
| 0.5–0.6 | 1.3 | 0.512 | 0.000 | [0.000, 0.750] |

Figure: `docs/paper/figures/fig4_reliability.png`, paper Fig. 4. Bins with fewer than 5 windows per run are not
drawn.

## Reading

- **Reliability is a small part of the Brier score.** PDAL's reliability term is 0.0032, 6% of its Brier score.
  Its resolution is the highest of the three arms, though the differences are within noise.
- **Better calibrated than regression.** The paired reliability difference against the MSE RI head excludes zero.
  The regression head issues overconfident probabilities: 3.3% of its forecasts exceed 0.5, and RI occurred in
  only 32% of those cases.
- **Systematic under-forecast.**
  - PDAL's mean forecast, 0.051, is below the observed rate (0.070), and well below the training rate (0.091).
  - The 0.1–0.2 bin carries most of it: forecast 0.146, observed 0.296, outside the calibrated band.
  - Its RI windows come from 7–11 storms per seed, so no single storm drives it.
  - This matches the error analysis: RI onsets retrieve analogs that mostly did not intensify.
- **ECE is above the calibrated null.** PDAL's ECE (0.030) is above the null's 95th percentile (0.024), with a
  per-seed tail probability of about 0.005.
  - The null ignores within-storm correlation, so this overstates the evidence.
  - The storm-bootstrap CI of PDAL's ECE, [0.019, 0.057], reaches below the null's 95th percentile.
  - Read it as a modest, real departure, not as "uncalibrated".
- **Untrained features are better calibrated in the large but resolve less.** Their mean forecast (0.093) tracks
  the training rate, because their neighbours are less label-sorted. Their reliability is the lowest, but so is
  their resolution. PDAL's sharper retrieval buys resolution at the cost of under-forecasting.
- **Range.** About 0.2% of PDAL forecasts exceed 0.5 (maximum 0.51). Calibration above about 0.4 cannot be
  assessed on these storms.

No recalibration (decided 2026-11-12): the analog fraction is reported as is.

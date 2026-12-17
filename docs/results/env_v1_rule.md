# Environment-aware analogs v1: reading rule

This rule was written and committed **before any v1 result was computed**, on 2026-11-12. It covers validation
only; the 2024–2025 test years are never read.

## Arms

All are scored on the same validation eval windows: those with complete environment predictors, complete SHIPS IR
predictors and a 12 h intensity history.

| Arm | Inputs |
|---|---|
| Persistence | ΔI24 = 0 |
| env GBT | 6 environment predictors (SHDC, DSST, COHC, RHMD, VMPI, VMPI − VMAX), best-track I_t, 12 h change |
| SHIPS-IR GBT | env GBT inputs + 16 SHIPS GOES IR predictors at t = 0 (IR00 items 2–17, listed in `env_analogs_v1.md`) |
| env + analogs (PDAL-rr) | env GBT inputs + analog products from environment-re-ranked PDAL analogs (k = 50, w = 0.25) |
| env + analogs (MSE) | env GBT inputs + analog products from MSE-feature analogs (k = 50, image distance only) |
| SHIPS-IR + analogs (PDAL-rr) | SHIPS-IR inputs + PDAL-rr analog products |
| SHIPS-IR + analogs (MSE) | SHIPS-IR inputs + MSE analog products |
| Env-re-ranked analogs alone | PDAL, k = 50, w = 0.25 (v0 design (a)), no GBT |

**Analog products.** ΔI24 forecast, RI probability, nowcast I_t, and the mean image distance to the top-k analogs.
- Training windows get them leave-storm-out: a window's own storm is excluded from its neighbours.
- Validation windows retrieve from the train database as before.
- PDAL and MSE products are computed per seed (3 seeds). The combined arms are fitted per seed and their metrics
  averaged.

**Gradient-boosted models.** Histogram GBT regressor (ΔI24) and classifier (RI). The hyperparameters are tuned by
grouped-by-storm 5-fold cross-validation on train only, on one small grid, identically for every arm (regressor by
MAE, classifier by Brier). Nothing is tuned on validation.

## What counts as "images add value"

A combined arm beats its no-image counterpart on ΔI24 MAE over all eval windows, with the whole paired 95%
storm-bootstrap CI (1,000 resamples, seed 0) of (combined − counterpart) below zero:
- env + analogs → env GBT;
- SHIPS-IR + analogs → SHIPS-IR GBT.

- **Primary comparison:** SHIPS-IR + analogs (PDAL-rr) against SHIPS-IR GBT, the strongest no-image baseline,
  which already contains SHIPS's own IR information. "Images add value" is claimed if this comparison meets the
  rule.
- **Secondary comparisons:** the other three. They are reported with the same rule and labelled secondary; four
  comparisons are made, and the verdict says so.
- **Not used for the verdict:** intensifying, under-48 h and RI-case MAE, RI Brier and ROC-AUC. They are reported
  with CIs for every combined arm against its counterpart.
- **Permutation importances** (on validation) of the analog inputs are descriptive only.

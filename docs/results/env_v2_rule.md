# Environment-aware analogs v2 (leave-one-season-out): reading rule

Written and committed **before any v2 result was computed**, on 2026-11-12. It uses the 2017–2023 storms only;
the 2024–2025 test years are never read (asserted on every storm ID).

## Primary comparison and pass rule (unchanged from `env_v1_rule.md`)

- **Primary:** SHIPS-IR + environment-re-ranked PDAL analogs (k = 50, w = 0.25) against SHIPS-IR GBT.
- **Pass ("images add value"):** the paired 95% storm-bootstrap CI (1,000 resamples, seed 0) of
  (combined − SHIPS-IR) ΔI24 MAE lies entirely below zero.
- **What changes:** only the evaluation design, now leave-one-season-out cross-validation over 2017–2023. The
  CI is computed over all held-out eval windows pooled across the 7 folds, resampling storms.

## Folds

For each season S in 2017–2023 (a storm's season is the year in its ATCF ID):
- **Training:** every analog-split storm (train or val list) not in S. **Held out:** the storms of S.
- **Nothing from S is used** for training, early stopping, standardization, tuning or the analog database.

**PDAL encoder.** The frozen configuration (`configs/final_config.yaml`), 1 seed (0), retrained on the training
seasons.
- **Stopping rule (the frozen config stops on 2023 validation kNN MAE, which a fold cannot use):** train for a
  fixed **12 epochs**, with the frozen schedule unchanged (1 warmup epoch, then cosine to zero at epoch 40), and
  keep the epoch-12 weights. No per-epoch selection.
  - 12 is the median best epoch of the three pinned frozen-config seeds (13, 3, 12). It is fixed now and not
    revisited after any fold result.
  - Dropping per-run checkpoint selection removes an advantage v1's analog arms had (their checkpoints were
    selected on 2023). If anything, this works against passing.
- **2023 disclosure.** The 2023 fold inherits more than the epoch count from its own season. The whole frozen
  configuration (lr, λ, loss, k = 50, w = 0.25) and the v1 feature set were chosen on 2023. The per-season table
  shows 2023 separately. The other six folds never touch their held-out season.
- **Label standardization** (z of I_t and ΔI24) uses the fold's training windows.

**Analog database and products.**
- The database holds the training seasons' windows only.
- Training windows get their products **leave-storm-out**. Held-out windows retrieve from the training database.
- Environment standardization for re-ranking uses the training rows.
- Products: analog ΔI24, P(RI), nowcast I_t, and the mean image distance to the top 50.

**Gradient-boosted models.** HistGradientBoosting regressor (ΔI24, scored by MAE) and classifier (RI, scored by
Brier), tuned by grouped-by-storm 5-fold CV inside the training seasons.
- **Wider grid:** learning rate {0.01, 0.03, 0.1} × iterations {100, 300, 1000} × max depth {2, 3, 5}.
- `max_leaf_nodes=None`, so depth governs.
- Early stopping on (`validation_fraction` 0.1, `n_iter_no_change` 10), so "iterations" is the cap.
- `random_state` 0, n_jobs for speed only.
- Identical for every arm and every fold.

## Arms (same held-out windows for every arm)

Persistence; env GBT; SHIPS-IR GBT; env + analogs; SHIPS-IR + analogs; re-ranked analogs alone (w = 0.25, k = 50).
The inputs are as in env v1: 6 environment predictors, best-track I_t, the 12 h change, and the 16 SHIPS IR00
predictors.

- **Rows:** windows with complete environment, SHIPS IR and 12 h history, as in v1, for both training and held-out
  rows.
- **Held-out evaluation:** eval-eligible windows only (t and t+24 h both best-track fixes).

## Reported

- **Pooled table:** ΔI24 MAE overall, intensifying (ΔI24 > 5 kt), storm age under 48 h and RI cases; RI Brier
  and ROC-AUC. Each arm with its own CI.
- **Paired CIs** for each combined arm minus its no-image counterpart:
  - SHIPS-IR + analogs − SHIPS-IR (**primary**);
  - env + analogs − env (**secondary**, read with the same rule);
  - analogs alone − SHIPS-IR and analogs alone − env (descriptive).
- **Per season:** n windows and storms, each arm's ΔI24 MAE, and SHIPS-IR + analogs − SHIPS-IR with a
  within-season storm-bootstrap CI (descriptive).
  - **"Seasons won"** = the number of the 7 seasons where the combined arm's point MAE is below SHIPS-IR's
    (descriptive, not a test).
- The storms evaluated, the tuned settings per fold, and the encoders' training time and peaks.

## Implementation gates (fold 2023 runs first; if any gate fails, stop before the other six folds)

Fold 2023 trains on exactly the original train split.

1. **Hard gate:** the held-out rows are the 546 windows of env v1, and persistence gives 12.87 kt.
2. **Loop check:** each per-epoch train loss through epoch 12 is within 5% of
   `pdal_v2b/pdal_lr1e-4_s0/log.csv`. Same storms, seed, sampler and schedule. The augmentation RNG streams
   differ, because v1 evaluates every epoch, so the match is not exact.
3. **Sanity band:** SHIPS-IR GBT within ±0.5 kt of v1's 9.72, and re-ranked analogs alone within ±1.0 kt of v1's
   9.69. Neither is exact: one unselected seed, and the wider grid.

**Comparison count.** 1 primary and 1 secondary rule comparison, plus every descriptive CI, counted in the report.

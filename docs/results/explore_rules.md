# Exploration v1: reading rules

Written and committed **before any exploration result was computed**, on 2026-11-12. Validation (2023) and the
leave-one-season-out folds of `env_v2_rule.md` only; the 2024–2025 test years are never read.

**Shared conventions:**
- "Analogs" are the environment-re-ranked PDAL analogs: k = 50, w = 0.25, one per storm, inverse-distance weights
  1/(d + 1e-6) on the combined distance.
- Validation uses the three pinned frozen-config seeds and env v1's 546 windows. Per-window scores are averaged
  over the seeds.
- The LOSO folds use each fold's seed-0 encoder and the pooled held-out windows of `env_v2`.
- CIs are paired 95% storm bootstraps (1,000 resamples, seed 0). "CI below zero" means the whole interval is below
  zero.

## a. Probabilistic analogs (no training)

- **Analog forecast distribution:** the 50 analogs' ΔI24 values with their IDW weights.
- **Baseline:** a gradient-boosted quantile model on SHIPS-IR inputs.
  - HistGradientBoosting with quantile loss at τ = 0.05, 0.10, …, 0.95 (19 levels).
  - Each level reuses the hyperparameters tuned for that setting's SHIPS-IR ΔI24 regressor: v1 grid on
    validation, the env_v2 fold's wider-grid choice in LOSO. No separate quantile tuning.
  - The 19 predictions are sorted per window, which removes any quantile crossing.
- **Primary metric (CRPS):** the quantile-score approximation over the same 19 levels for both methods:
  CRPS ≈ (2/19) Σ_τ ρ_τ(y − q_τ).
  - Analog quantiles are weighted empirical quantiles: the smallest neighbour value whose cumulative weight
    reaches τ.
  - The exact weighted-ensemble CRPS of the analogs is also reported (descriptive).
- **Also reported:**
  - 80% interval coverage and width (q0.10–q0.90), and 90% (q0.05–q0.95);
  - spread–skill: the Spearman correlation between the 80% width and |y − median|, plus a plot of mean |error| by
    spread quintile, for both methods and both settings.
- **Pass:** pooled LOSO analog CRPS − quantile SHIPS-IR CRPS, with the CI below zero (**primary**). The same
  comparison on validation is **secondary**. 2 rule comparisons.

## b. Longer lead times (no training)

- **Leads:** L = 48 h and 72 h.
- **Eval-eligible:** a validation window from the 546 whose anchor t is a best-track fix and whose t+L is also a
  best-track fix of the same storm. Fix means a synoptic HURDAT2 record (any status).
- **Truth:** ΔI_L = I(t+L) − I(t).
- **Analog forecast:** the **same retrieved analogs** as for ΔI24 (k = 50, re-ranked, from the train database).
  - A neighbour without a best-track fix at its own t+L is skipped, and the IDW weights are renormalized over the
    rest.
  - A window left with no neighbour is dropped from every arm (the count is reported).
- **Training rows (for the GBTs):** env v1's training rows (complete predictors) whose t+L is a best-track fix.
  - Their analog products are leave-storm-out, with the same skipping.
  - Products: analog ΔI_L, analog nowcast I_t, and mean image distance (P(RI) is defined at 24 h and is not used).
- **Arms per lead:**
  - persistence;
  - SHIPS-IR GBT, retrained on ΔI_L with v1's grid and grouped-by-storm 5-fold CV;
  - SHIPS-IR + analogs (the 3 products, per seed);
  - analogs alone (descriptive).
- **Pass:** at 48 h or at 72 h, SHIPS-IR + analogs − SHIPS-IR ΔI_L MAE has its CI below zero. 2 rule
  comparisons; either one passing suffices, and the report notes that multiplicity.

## c. Longer-history encoder (training, validation only, 3 seeds)

- **Encoder:** the frozen config, with input frames t−24, −18, −12, −6, −3 h and t (6 channels).
  - The first conv is initialized with the pretrained RGB weights averaged over RGB and repeated over the 6
    channels.
  - The input is normalized with the RGB-averaged ImageNet mean and SD.
  - Seeds 0–2; early stopping on 2023 validation kNN (k = 10) ΔI24 MAE, patience 8, as the frozen config does.
- **Window requirement:** all 6 frames must exist. The window code requires every 3 h frame from t−24 h to t, so 9
  frames, which is slightly stricter than 6. Disclosed.
- **Same windows for both encoders:**
  - queries: the 546 validation windows that also have the 24 h history;
  - database and GBT training rows: train windows that also have it.
  - The 3-frame encoder uses its pinned embeddings, restricted the same way.
- **Arms:**
  - SHIPS-IR GBT, refitted on the restricted training rows;
  - SHIPS-IR + 3-frame analogs;
  - SHIPS-IR + 24 h-history analogs;
  - each encoder's analogs alone.
  - GBT tuning as in v1 (same grid, grouped 5-fold CV on train).
- **Pass:** SHIPS-IR + 24 h-history analogs − SHIPS-IR ΔI24 MAE, with the CI below zero. 1 rule comparison.
- **Descriptive:** 6-frame − 3-frame, standalone and inside SHIPS-IR + analogs.

**Comparison count.** 5 rule comparisons (a: 2, b: 2, c: 1). Every other CI is descriptive and counted in
`explore_v1.md`.

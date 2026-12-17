# Frozen configuration for the final (test) run

The configuration the paper will use, chosen from the 2023 validation storms only. The 2024–2025 test split has
not been read. The machine-readable version is `configs/final_config.yaml`.

## Selection rule

This rule was written and committed before any Version 3 ablation result existed.

1. **Start from the base.** That is the tuned PDAL configuration from the Version 2 follow-up: 2-D label with
   λ = 1, the 3-frame input, scale-invariant PDAL, lr 1×10⁻⁴, warmup + cosine schedule over 40 epochs, patience 8,
   and k = 50 inverse-distance retrieval.
2. **Group the ablations into dimensions:** label (1-D vs 2-D), input (1 vs 3 frames), λ (0.5, 1, 2), and loss
   (scale-invariant, plain, absolute, triplet).
3. **Switch only on clear evidence.** An alternative replaces the base in its dimension only if its ΔI24 MAE on the
   568 eval-eligible windows is lower than the base's, and the paired 95% storm-bootstrap CI of (alternative − base)
   lies entirely below zero.
   - If several alternatives in one dimension qualify, the one with the lowest selection-set ΔI24 MAE wins. The
     selection set is all 1,431 filtered validation windows, mean of 3 seeds.
   - Otherwise the base choice stays: a difference inside storm-sampling noise is not a reason to change a
     configuration already tuned on the same storms.
4. **Fix retrieval at k = 50 with inverse-distance weights.** The follow-up grid found softmax weighting within
   0.05 kt of IDW, and IDW has no extra parameter.
5. **Recompute the RI alert threshold for the final configuration.** It is the F1-best threshold on the validation
   eval windows, with the 3 seeds pooled. It is then fixed for the test run and not re-tuned on test.

## Chosen configuration

**The rule kept the base configuration in every dimension.** No ablation lowered ΔI24 MAE with a paired CI
entirely below zero (`pdal_v3.md`). Differences are "alternative − base", in kt, with 95% storm-bootstrap CIs.

| Setting | Value | Why |
|---|---|---|
| Label | 2-D, (z(I_t), λ·z(ΔI24)) | 1-D (intensity only) is worse on ΔI24 by +1.25 [+0.68, +1.76] |
| λ | 1 | 0.5 differs by −0.06 [−0.36, +0.19] and 2 by +0.12 [−0.14, +0.35]; neither qualifies |
| Input | 3 frames [t−6 h, t−3 h, t] | Single frame differs on ΔI24 by +0.00 [−0.57, +0.46] and is worse on nowcast by +0.64 [+0.19, +1.09] |
| Loss | Scale-invariant PDAL | Plain (+0.00) and absolute (+0.02) PDAL are equal within noise; triplet is worse by +0.41 [+0.06, +0.70] |
| Backbone and head | ResNet-34 (ImageNet weights), 512→256→256, L2-normalized | Unchanged since Version 1 |
| Optimizer | AdamW, lr 1×10⁻⁴, weight decay 0.01 | The lr grid {1e-4, 3e-4, 1e-3} picked 1e-4 on selection ΔI24 MAE (10.52 / 10.82 / 12.27) |
| Schedule | 1 warmup epoch, then cosine to zero at epoch 40; patience 8 | The follow-up's fair-tuning budget, shared with the MSE baseline |
| Batch | 128, at most 4 windows per storm | Unchanged since Version 1 |
| Seeds | 0, 1, 2 | Results reported as mean ± std |
| Retrieval | k = 50, inverse-distance weights, one neighbour per storm | Rule 4. More neighbours helped every metric, and k = 50 was the best k |
| RI alert threshold | 0.115 | F1-best on validation with seeds pooled; at exactly 0.115: hit rate 0.70, false-alarm ratio 0.69 |

### Baselines frozen with it

- **Persistence and the 12 h trend.**
- **Tuned MSE regression with an RI head** (lr 3×10⁻⁴, same schedule).
- **Frozen ImageNet features + kNN**, using raw features with IDW and k = 20, the stronger variant on validation.
- **NHC OFCL** from the ATCF a-decks.

### Decisions (John, 2026-11-12)

1. **λ stays at 1,** per the pre-committed rule. The ablation table reports λ = 0.5's nowcast gain
   (−0.60 [−1.09, −0.18] kt) and RI Brier gain (−0.0040 [−0.0081, −0.0007]); the paper states both.
2. **The test run reuses the pinned checkpoints;** nothing is retrained.
3. **The main analog pool is train-only.** An extra row, labelled **"operational (train + 2023 database)"**, runs
   alongside at test time.
   - Same checkpoints, k = 50, IDW and the 0.115 threshold.
   - The database adds all 1,431 filtered 2023 validation windows, embedded with the same checkpoint
     (`tc_analogs.final_db`, kind `"train+val"`).
   - This row was not validated and is reported as a separate, clearly labelled row.
4. **NHC OFCL goes in the test table.** The download is prepared but not run:
   - `scripts/fetch_test_adecks.py` lists the 49 test a-deck URLs (dry run, the default).
   - It downloads only with `--download --final-test-run`.
   - Nothing has been fetched or evaluated for 2024–2025.
5. **H3 concerns calibration:** "the fraction of analogs that underwent RI is a calibrated RI probability."
   Evaluated in `h3_calibration.md`. Recalibration is not part of the frozen configuration.

6. **Status filter (decided):** TS/HU status is required at the start frame only, the anchor time t; land is
   checked at t and t+24 h. This is the code as built.
   - A sensitivity row, "t+24 h tropical filter (evaluation and retrieval database)", is reported alongside, with
     no retraining (`tc_analogs.v3_status_check`).
   - On validation it covers 494 windows: PDAL 10.43 kt; PDAL − MSE −1.05 [−1.55, −0.58] kt.
7. **The 11-frame window requirement is unchanged.** Requiring every frame up to t+24 h removes 477 training
   windows: 7.3% of those that would exist if only the input frames were required. The paper states this as a
   limitation.

### For the test run
**One command:** `python -m tc_analogs.final_run --split test --final-test-run`, with `TC_ANALOGS_WORKERS=0`. Its
validation rehearsal (`python -m tc_analogs.final_run`) reproduces the reported validation numbers (`docs/review/README.md`).

1. **Use the pinned checkpoints; do not retrain.** `configs/final_config.yaml` → `checkpoints` lists the 3 PDAL
   and 3 MSE checkpoints, with SHA-256 hashes, that every validation number and the RI threshold were computed with.
   Retraining would give different weights, because training is not bit-reproducible (bf16, cuDNN). The threshold
   and k were not fitted to those new weights.
2. **Embed the 2024–2025 windows with these checkpoints.** Retrieve from the train-split database with k = 50 and
   inverse-distance weights, apply the 0.115 RI threshold, and evaluate once.
3. **Report** the same metrics and storm-bootstrap CIs against the frozen baselines. For NHC OFCL, the 2024–2025
   a-decks are fetched at test time by `tc_analogs.final_run`'s preflight (or `scripts/fetch_test_adecks.py --download
   --final-test-run`), not before.

4. **Run the operational row alongside** (decision 3), with the train + 2023 database and nothing else changed.

Nothing is re-tuned on test.

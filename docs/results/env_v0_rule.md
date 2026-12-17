# Environment-aware analogs v0: reading rule

This rule was written and committed **before any env v0 result was read**, on 2026-11-12. The run was in progress
and its log had not been opened.

The grid is 2 embeddings (PDAL, MSE features) × k ∈ {20, 50} × w ∈ {0, 0.25, 0.5, 1, 2}, plus a "w = 0,
env-complete database" reference per embedding and k. It is evaluated on 31 validation storms, so the best of 20
cells is optimistic. The verdict is therefore read as follows.

1. **Primary comparison:** PDAL embedding with k = 50, the frozen setting.
   - The w > 0 cell with the lowest overall ΔI24 MAE is that row's "best w".
   - **"Environment helps the analogs"** is claimed only if that best w improves ΔI24 MAE against both references
     below, with the paired 95% storm-bootstrap CI entirely below zero against each:
     - w = 0, the current analogs;
     - the w = 0 env-complete database. This guards against the gain being a database change.
2. **Intensifying, young and RI windows** are reported for every cell. A gain claimed on them uses the same CI rule,
   with the same best w; w is not re-picked per subgroup.
3. **"Beats the environment-only baseline"** means the cell's ΔI24 MAE CI against the better of env_lin and env_gbt
   lies entirely below zero.
4. **MSE features and k = 20 are secondary.** They are reported and not used to choose the claim.
5. **Leakage control.** The predictor pot (VMPI − VMAX) contains best-track current intensity. Any gain is
   re-checked with a five-predictor distance (without pot). If the gain disappears without pot, it is reported as
   "current-intensity information", not environment.
6. **The verdict states the multiplicity.** w was selected from 4 values on the same storms.

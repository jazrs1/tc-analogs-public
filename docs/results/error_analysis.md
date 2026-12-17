# Error analysis: frozen PDAL against tuned MSE (validation)

No training: the saved embeddings and predictions are reused (`tc_analogs.v3_errors`). The set is the 568
eval-eligible 2023 validation windows from 31 storms, with errors averaged over 3 seeds. The 2024–2025 test split
was not read. Figures: `figures/v3/per_storm.png` and `figures/v3/gallery.png`.

## Findings

- **PDAL beats regression in 23 of 31 storms.**
  - Largest gains: Fernanda (−6.3 kt, an East Pacific category 4 with 4 RI windows) and several weak Atlantic
    storms (Arlene, Emily, Sean, Rina).
  - Largest losses: Jose (+2.8, 4 windows), Beatriz (+2.1, 3 windows, 2 of them RI), Hilary (+1.1, 5 RI windows)
    and Lidia (+1.0).
  - The PDAL − MSE difference correlates only weakly with a storm's peak intensity (Spearman +0.22).
- **The gain comes from steady and weakening situations.**
  - Weakening windows: −5.5 kt [−6.5, −4.6].
  - Steady windows: −1.2 kt [−2.0, −0.1].
  - Intensifying windows: PDAL is *worse* than regression by +3.0 kt [+2.0, +4.1].
  - This is the shrinkage problem. Both methods under-forecast intensification (biases −13.9 and −8.5 kt), but
    regression's overall warm bias (+4.4 kt) partly offsets it.
- **Storm age shows the same split.**
  - In the first 48 h after the first best-track fix, PDAL is worse by +1.5 kt [+0.2, +2.8]. That period holds 26 of
    the 40 RI windows.
  - Later in a storm's life, PDAL is better by −2.2 kt [−3.0, −1.4].
- **Land does not change the picture.**
  - Windows with land within 200 km of the centre (47 windows, 10 storms) are harder for both methods: MAE 12.0
    against 10.1 kt over open ocean.
  - PDAL's advantage holds in both groups: −1.9 kt [−3.3, −0.7] near land and −1.3 kt [−1.9, −0.7] over open ocean.
- **The gallery shows when analogs work and when they fail.**
  - They work for mature, symmetric hurricanes in steady decline: Lee and Franklin, where the analogs are
    eyed hurricanes that also weakened.
  - They miss RI onsets (Dora at 90 kt, Calvin at 70 kt). There, the closest analogs are similar-looking storms
    that mostly did not intensify.
  - The large errors are sudden weakenings that the analogs did not foresee: Idalia at landfall approach, Norma.

## Per storm, sorted by PDAL − MSE ΔI24 MAE (kt)

| Storm | Basin | Peak (kt) | Windows | RI | PDAL MAE | MSE MAE | Persistence MAE | PDAL − MSE |
|---|---|---|---|---|---|---|---|---|
| Fernanda (EP072023) | EP | 115 | 17 | 4 | 23.0 | 29.3 | 32.6 | -6.3 |
| Arlene (AL022023) | AL | 35 | 4 | 0 | 5.2 | 10.9 | 8.8 | -5.7 |
| Emily (AL072023) | AL | 45 | 5 | 0 | 6.3 | 10.3 | 9.0 | -4.0 |
| Sean (AL192023) | AL | 40 | 10 | 0 | 6.9 | 10.6 | 4.5 | -3.7 |
| Rina (AL182023) | AL | 45 | 11 | 0 | 4.7 | 7.8 | 6.8 | -3.1 |
| Tammy (AL202023) | AL | 95 | 40 | 1 | 8.1 | 10.8 | 11.5 | -2.7 |
| Philippe (AL172023) | AL | 50 | 47 | 0 | 3.9 | 6.5 | 3.9 | -2.7 |
| Nigel (AL152023) | AL | 85 | 17 | 0 | 7.0 | 9.7 | 11.8 | -2.6 |
| Katia (AL122023) | AL | 50 | 8 | 0 | 5.5 | 7.8 | 8.8 | -2.3 |
| Pilar (EP192023) | EP | 55 | 27 | 0 | 8.8 | 10.9 | 6.7 | -2.1 |
| Adrian (EP012023) | EP | 90 | 19 | 1 | 13.1 | 15.2 | 19.7 | -2.0 |
| Eugene (EP062023) | EP | 60 | 7 | 0 | 17.2 | 18.8 | 20.0 | -1.6 |
| Bret (AL032023) | AL | 60 | 16 | 0 | 5.9 | 7.4 | 9.4 | -1.5 |
| Dora (EP052023) | EP | 130 | 48 | 8 | 18.1 | 19.5 | 16.9 | -1.3 |
| Norma (EP172023) | EP | 115 | 17 | 5 | 22.1 | 23.1 | 25.0 | -1.1 |
| Franklin (AL082023) | AL | 130 | 41 | 3 | 10.0 | 11.0 | 14.6 | -1.0 |
| Irwin (EP102023) | EP | 40 | 8 | 0 | 5.0 | 5.8 | 3.8 | -0.8 |
| Kenneth (EP132023) | EP | 45 | 11 | 0 | 5.7 | 6.4 | 7.7 | -0.8 |
| Lee (AL132023) | AL | 145 | 32 | 5 | 13.5 | 14.1 | 21.1 | -0.6 |
| Margot (AL142023) | AL | 80 | 31 | 0 | 6.9 | 7.5 | 8.2 | -0.6 |
| Idalia (AL102023) | AL | 115 | 9 | 2 | 17.0 | 17.3 | 25.0 | -0.3 |
| Calvin (EP032023) | EP | 110 | 31 | 3 | 9.8 | 10.0 | 17.4 | -0.2 |
| Ramon (EP202023) | EP | 40 | 7 | 0 | 6.2 | 6.4 | 6.4 | -0.2 |
| Gert (AL062023) | AL | 50 | 12 | 0 | 6.8 | 6.6 | 7.9 | +0.2 |
| Cindy (AL042023) | AL | 50 | 9 | 0 | 8.2 | 8.0 | 7.2 | +0.2 |
| Greg (EP082023) | EP | 45 | 13 | 0 | 5.1 | 4.8 | 6.5 | +0.3 |
| Don (AL052023) | AL | 65 | 25 | 0 | 9.4 | 8.9 | 8.6 | +0.4 |
| Lidia (EP152023) | EP | 120 | 27 | 1 | 8.0 | 7.0 | 8.9 | +1.0 |
| Hilary (EP092023) | EP | 120 | 12 | 5 | 21.3 | 20.1 | 34.6 | +1.1 |
| Beatriz (EP022023) | EP | 75 | 3 | 2 | 13.2 | 11.1 | 30.0 | +2.1 |
| Jose (AL112023) | AL | 55 | 4 | 0 | 11.6 | 8.8 | 10.0 | +2.8 |

## By situation (PDAL − MSE with 95% storm-bootstrap CI)

| Group | Windows | Storms | RI | PDAL MAE | MSE MAE | Persistence MAE | PDAL bias | MSE bias | PDAL − MSE |
|---|---|---|---|---|---|---|---|---|---|
| all | 568 | 31 | 40 | 10.3 | 11.6 | 13.1 | -0.8 | +4.4 | -1.33 [-1.98, -0.74] |
| tendency: intensifying | 161 | 26 | 40 | 15.2 | 12.1 | 21.9 | -13.9 | -8.5 | +3.04 [+1.96, +4.13] |
| tendency: steady | 227 | 29 | 0 | 5.9 | 7.0 | 3.4 | -0.6 | +4.0 | -1.15 [-2.03, -0.08] |
| tendency: weakening | 180 | 28 | 0 | 11.5 | 17.0 | 17.5 | +10.8 | +16.5 | -5.47 [-6.47, -4.55] |
| open ocean (no land within 200 km) | 521 | 30 | 35 | 10.1 | 11.4 | 13.0 | -1.1 | +4.1 | -1.28 [-1.88, -0.73] |
| near land (within 200 km) | 47 | 10 | 5 | 12.0 | 14.0 | 14.4 | +2.8 | +7.5 | -1.94 [-3.33, -0.67] |
| storm age < 48 h | 129 | 27 | 26 | 12.1 | 10.6 | 16.9 | -8.3 | -3.2 | +1.53 [+0.21, +2.75] |
| storm age >= 48 h | 439 | 30 | 14 | 9.8 | 11.9 | 12.0 | +1.5 | +6.7 | -2.17 [-3.04, -1.41] |
| basin: AL | 321 | 17 | 11 | 8.0 | 9.6 | 10.7 | -1.0 | +4.1 | -1.52 [-2.17, -0.87] |
| basin: EP | 247 | 14 | 29 | 13.2 | 14.3 | 16.3 | -0.5 | +4.8 | -1.09 [-2.14, -0.18] |

PDAL better than MSE in 23 of 31 storms. Spearman correlation of (PDAL − MSE) with peak intensity: +0.22.

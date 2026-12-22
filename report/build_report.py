"""Build report/tc_analogs_report.pdf (technical report, not peer-reviewed).

    python report/build_report.py            # needs reportlab; uses Times New Roman if present

Every number in the text and tables comes from a results file in docs/results/; report/SOURCES.md maps each one.
Font: Times New Roman from the system fonts (Windows), else Liberation Serif (metric-compatible) if installed.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

HERE = Path(__file__).resolve().parent
OUT = HERE / "tc_analogs_report.pdf"
TITLE = "Analog Retrieval vs. Direct Regression for Satellite-Based Tropical Cyclone Intensity Change"


def register_fonts():
    candidates = [
        (Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts", ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf")),
        (Path("/usr/share/fonts/truetype/msttcorefonts"), ("Times_New_Roman.ttf", "Times_New_Roman_Bold.ttf",
                                                           "Times_New_Roman_Italic.ttf", "Times_New_Roman_Bold_Italic.ttf")),
        (Path("/usr/share/fonts/truetype/liberation"), ("LiberationSerif-Regular.ttf", "LiberationSerif-Bold.ttf",
                                                        "LiberationSerif-Italic.ttf", "LiberationSerif-BoldItalic.ttf")),
    ]
    for d, files in candidates:
        if all((d / f).is_file() for f in files):
            for name, f in zip(("Serif", "Serif-Bold", "Serif-Italic", "Serif-BoldItalic"), files):
                pdfmetrics.registerFont(TTFont(name, str(d / f)))
            pdfmetrics.registerFontFamily("Serif", normal="Serif", bold="Serif-Bold", italic="Serif-Italic",
                                          boldItalic="Serif-BoldItalic")
            return
    raise SystemExit("Times New Roman or Liberation Serif not found")


register_fonts()
BODY = ParagraphStyle("body", fontName="Serif", fontSize=12, leading=14.5, alignment=TA_JUSTIFY, spaceAfter=6)
TITLE_S = ParagraphStyle("title", parent=BODY, fontName="Serif-Bold", fontSize=16, leading=19, alignment=TA_CENTER,
                         spaceAfter=10)
CENTER = ParagraphStyle("center", parent=BODY, alignment=TA_CENTER, spaceAfter=2)
H1 = ParagraphStyle("h1", parent=BODY, fontName="Serif-Bold", fontSize=12, spaceBefore=8, spaceAfter=4,
                    alignment=0, keepWithNext=1)
CAP = ParagraphStyle("cap", parent=BODY, fontSize=10.5, leading=12.5, spaceBefore=4, spaceAfter=3, alignment=0)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=10, leading=11.5, alignment=0, spaceAfter=0)
REF = ParagraphStyle("ref", parent=BODY, fontSize=11, leading=13, leftIndent=18, firstLineIndent=-18, alignment=0,
                     spaceAfter=3)
ABS = ParagraphStyle("abs", parent=BODY, leftIndent=24, rightIndent=24)


def P(text, style=BODY):
    return Paragraph(text, style)


SEC = [0]


def H(text):
    SEC[0] += 1
    return P(f"{SEC[0]}. {text}", H1)


def table(caption, rows, widths):
    data = [[Paragraph(f"<b>{c}</b>" if i == 0 else c, CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * inch for w in widths], repeatRows=1, hAlign="CENTER")
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                           ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
    return KeepTogether([P(caption, CAP), t, Spacer(1, 6)])


def story():
    s = [P(TITLE, TITLE_S), P("John Azer", CENTER),
         P("<i>Technical report, not peer-reviewed. December 2026.</i>", CENTER),
         P("Code, rules and results: https://github.com/jazrs1/tc-analogs-public", CENTER), Spacer(1, 8)]

    s += [P("<b>Abstract.</b> Can a forecast of 24 h tropical cyclone intensity change (ΔI24) be improved by retrieving "
            "similar past storms from a learned embedding of geostationary infrared imagery, rather than regressing "
            "the change directly from the same network? Using GOES band-13 imagery of 304 Atlantic and East Pacific "
            "storms (2017–2025), I compared k-nearest-neighbour retrieval on the penultimate features of a regression "
            "network with that network's own regression head, under rules written before each evaluation. On a "
            "single, pre-committed run on the held-out 2024–2025 seasons (530 windows, 43 storms), retrieval reduced "
            "ΔI24 mean absolute error from 14.97 to 13.47 kt (−1.50 kt, 95% storm-bootstrap CI [−2.29, −0.78]), "
            "repeating a leave-one-season-out result on 2017–2023 (−1.74 kt [−2.21, −1.29], 7 of 7 seasons). The "
            "test result is driven by the East Pacific (−2.09 kt [−3.15, −1.16]); in the Atlantic the CI crosses zero "
            "(−0.58 kt [−1.58, +0.34]; by-basin numbers are descriptive, not pre-registered). A "
            "secondary nowcast comparison failed on the test years. The image-based arms have higher error than a SHIPS-IR "
            "statistical baseline, analog products do not improve it, and retrieval shrinks rapid-intensification "
            "forecasts toward the mean.", ABS)]

    s += [H("Introduction"),
          P("Analog forecasting predicts the future of a system from the observed futures of past states that "
            "resemble it. For tropical cyclones (TCs), deep networks trained on infrared (IR) imagery can provide the "
            "notion of resemblance. This report asks a narrow question: given one trained convolutional network, is "
            "it better to read the intensity change from its regression output or to retrieve the network's nearest "
            "training cases in feature space and average their observed changes? A second encoder, trained with the "
            "Pairwise Distance Alignment Loss (PDAL) [1], which shapes the embedding so that distances track label "
            "distances, was included as a comparison arm."),
          P("The study was run as a sequence of pre-registered tests. Each evaluation had a rule file committed before "
            "its result was computed, the 2023 season served as validation for every design choice, a "
            "leave-one-season-out (LOSO) verification tested the main comparisons out of season, and the 2024–2025 "
            "seasons were read once, at the end, with a frozen configuration. Negative results are reported with the "
            "same weight as positive ones.")]

    s += [H("Data"),
          P("Storm-centred 224 × 224 crops of GOES-16/17/18/19 ABI band 13 (10.3 µm) brightness temperature [2] were "
            "taken every 3 h from NOAA's open data on AWS, for Atlantic (AL) and East Pacific (EP) storms of "
            "2017–2025. Labels are HURDAT2 best-track intensities [3], interpolated between fixes. A window is "
            "anchored at time t and needs every 3-hourly frame from t − 6 h to t + 24 h. Windows over land at t or "
            "t + 24 h, or not of tropical storm or hurricane status at t, are removed; GOES-17 frames with known "
            "cooling-system defects are excluded. Evaluation uses only eval-eligible windows, whose t and t + 24 h "
            "are both best-track fixes."),
          P("The 304 storms are split by season: 221 for training (2017–2022; 6,091 windows from 187 storms with "
            "usable windows), 34 for validation (2023; 1,431 windows, 568 eval-eligible from 31 storms) and 49 for "
            "testing (2024–2025; 1,305 windows, 530 eval-eligible from 43 storms). Six test storms have no usable "
            "window. Environmental predictors and the IR00 items for the statistical baselines come from the SHIPS "
            "developmental data [4, 5] at lead 0; NHC official forecasts (OFCL) come from the ATCF a-decks.")]

    s += [H("Methods"),
          P("<b>Regression network (MSE).</b> A ResNet-34 [6] (ImageNet initialization) takes the three frames "
            "[t − 6 h, t − 3 h, t], clipped to 180–320 K and scaled, as channels. A head 512 → 256 → 3 outputs the "
            "standardized current intensity I<sub>t</sub>, the standardized ΔI24 and a rapid-intensification (RI, "
            "ΔI24 ≥ 30 kt [7]) logit, trained with squared error on the first two and binary cross-entropy on the "
            "third (AdamW, learning rate 3 × 10<super>−4</super>, 40-epoch cosine schedule, 3 seeds)."),
          P("<b>Retrieval.</b> For each query window, the 256-dimensional penultimate (ReLU) features are "
            "L2-normalized and its k = 50 nearest training windows are found, at most one per storm, weighted by "
            "inverse distance. The ΔI24 forecast is the weighted mean of the neighbours' observed ΔI24 and the "
            "nowcast the weighted mean of their I<sub>t</sub>. The database is the training split only. <i>MSE "
            "features + kNN</i> and the <i>MSE head</i> therefore share every weight; only the read-out differs."),
          P("<b>PDAL encoder.</b> The same backbone and input with a 512 → 256 → 256 L2-normalized head, trained with "
            "the scale-invariant PDAL [1] on the label (z(I<sub>t</sub>), z(ΔI24)) (AdamW, 10<super>−4</super>, "
            "3 seeds), with the same retrieval. Its configuration was frozen on 2023 by a pre-committed ablation "
            "rule that kept the base setting in every dimension."),
          P("<b>Arm E.</b> A ResNet-18 on the single frame at t trained with L1 loss on I<sub>t</sub>, an existing "
            "intensity-estimation recipe retrained on the same training split; it serves as the nowcast reference."),
          P("<b>Baselines.</b> Persistence (ΔI24 = 0); the 12 h trend; frozen ImageNet features with kNN; and "
            "gradient-boosted trees on SHIPS predictors (shear, SST, ocean heat content, mid-level humidity, maximum "
            "potential intensity and its difference from the current intensity), I<sub>t</sub>, the 12 h change and "
            "the 16 SHIPS IR items (<i>SHIPS-IR</i>), optionally with the analog products added (<i>SHIPS-IR + "
            "analogs</i>). The trees use hyperparameters chosen by grouped cross-validation on the training split. "
            "NHC OFCL is shown as an upper reference, not a competitor.")]

    s += [H("Evaluation protocol"),
          P("Every comparison is a paired difference of mean absolute error (MAE), first − second, in knots. Each "
            "arm's MAE is the mean over its 3 seeds. Uncertainty is a paired 95% storm bootstrap [8]: 1,000 resamples of "
            "whole storms with replacement (seed 0), the seed mean taken inside each resample, percentile interval. "
            "A comparison passes only if the whole CI lies below zero."),
          P("<b>Rules first.</b> Each study's rule file fixed its comparisons, metrics and pass rule before any of its "
            "results existed. <b>LOSO verification</b> refit the networks once per held-out season, 2017–2023, "
            "against three comparisons. Implementation gates ran on the 2023 fold first; after two gate failures, two "
            "amendments changed the gates' thresholds (not the comparisons), each written down before the remaining "
            "folds ran. <b>The one-shot test</b> evaluated the frozen, hash-checked "
            "checkpoints on 2024–2025 exactly once, after a label-free pre-flight of the test inputs. It had two rule "
            "comparisons: the primary (MSE features + kNN − MSE head, ΔI24 MAE) and a secondary (PDAL + kNN − arm E, "
            "nowcast MAE), each read without multiplicity correction. Everything else from the test run is "
            "descriptive.")]

    s += [H("Results"),
          table("Table 1. The two pre-committed test comparisons (2024–2025; 530 windows, 43 storms).", [
              ["Rule", "Comparison (first − second)", "First (kt)", "Second (kt)", "Difference [95% CI]", "Verdict"],
              ["Primary", "MSE features + kNN − MSE head, ΔI24 MAE", "13.47", "14.97", "−1.50 [−2.29, −0.78]", "PASS"],
              ["Secondary", "PDAL + kNN − arm E, nowcast MAE", "8.08", "7.79", "+0.29 [−0.41, +1.01]", "FAIL"],
          ], [0.75, 2.05, 0.65, 0.7, 1.35, 0.6]),
          P("The primary comparison passes: the same network forecasts ΔI24 better through retrieval than through its "
            "regression head on seasons it never saw. The secondary fails; arm E (7.72, 7.53 and 8.11 kt by seed) is "
            "ahead on the point estimate, as it was on 2023 (+0.29 [−0.37, +1.03])."),
          table("Table 2. Test set, all eval-eligible windows (descriptive). Seed mean [95% storm-bootstrap CI].", [
              ["Method", "ΔI24 MAE (kt)", "Skill vs persistence", "MAE on RI cases (kt)", "Nowcast MAE (kt)",
               "RI ROC-AUC"],
              ["PDAL + kNN", "13.09 [11.04, 15.34]", "0.18", "29.3", "8.08", "0.753"],
              ["MSE features + kNN", "13.47 [11.43, 15.70]", "0.16", "27.4", "8.27", "0.772"],
              ["MSE head (direct)", "14.97 [13.20, 16.96]", "0.06", "23.2", "10.06", "0.787"],
              ["Frozen ImageNet + kNN", "15.13 [13.20, 17.42]", "0.05", "29.6", "9.51", "0.662"],
              ["Persistence", "15.95 [13.42, 18.72]", "0.00", "40.3", "–", "0.500"],
              ["12 h trend", "17.10 [14.24, 20.29]", "−0.07", "20.6", "–", "0.620"],
          ], [1.6, 1.45, 0.85, 0.95, 0.85, 0.75]),
          table("Table 3. Leave-one-season-out verification, 2017–2023 (pre-committed rule).", [
              ["#", "Comparison", "Difference [95% CI]", "Seasons won", "Verdict"],
              ["1", "MSE features + kNN − MSE head, ΔI24 MAE (kt); 3,134 windows, 217 storms",
               "−1.74 [−2.21, −1.29]", "7 of 7", "PASS"],
              ["2", "PDAL + kNN − arm E, nowcast MAE (kt)", "−0.68 [−1.20, −0.18]", "3 of 7", "PASS"],
              ["3", "Analog − quantile SHIPS-IR 80% interval, |coverage − 0.80|; 3,062 windows",
               "−0.024 [−0.065, +0.019]", "5 of 7", "FAIL"],
          ], [0.3, 2.85, 1.45, 0.75, 0.6]),
          P("Out of season the retrieval advantage holds in every season and without 2023 (−1.68 [−2.23, −1.21]). The "
            "LOSO nowcast pass was carried by two seasons (2022 and 2018); it did not hold on the test years."),
          table("Table 4. Test-set baselines (descriptive). SHIPS-IR rows use the 512 windows with complete "
                "predictors; OFCL rows the 523 windows with a matched forecast.", [
              ["Method", "Windows", "ΔI24 MAE (kt)", "MAE on RI cases (kt)"],
              ["SHIPS-IR GBT", "512", "11.72 [10.07, 13.52]", "23.6"],
              ["SHIPS-IR + analogs GBT", "512", "11.87 [10.00, 13.78]", "24.4"],
              ["PDAL + kNN", "512", "13.29 [11.24, 15.59]", "29.7"],
              ["Persistence", "512", "15.97 [13.37, 18.82]", "40.6"],
              ["NHC OFCL (reference)", "523", "8.34 [7.23, 9.41]", "17.0"],
              ["MSE head (direct)", "523", "15.08 [13.35, 17.07]", "23.2"],
          ], [2.0, 0.8, 1.7, 1.4]),
          P("<b>The primary test result is driven by the East Pacific:</b> the difference is −2.09 kt [−3.15, −1.16] there "
            "(322 windows) and −0.58 kt [−1.58, +0.34] in the Atlantic (208 windows), where the CI crosses zero. These "
            "by-basin numbers are descriptive, not pre-registered.")]

    s += [H("Negative results"),
          P("<b>PDAL vs MSE features: no resolved difference on validation, a small PDAL advantage on test.</b> For "
            "retrieval, the PDAL − MSE features difference in ΔI24 MAE was −0.21 kt [−0.55, +0.14] on 2023 validation "
            "and −0.39 kt [−0.69, −0.09] on the test years; the test number is descriptive, not a pre-registered "
            "comparison. The two were not compared directly in LOSO."),
          P("<b>Analogs add no skill beyond SHIPS-IR.</b> Adding analog products to the SHIPS-IR trees changed ΔI24 MAE "
            "by −0.10 kt [−0.41, +0.20] in LOSO (rule failed) and from 11.72 to 11.87 kt on the test years. On the test "
            "set SHIPS-IR alone has lower ΔI24 MAE than PDAL + kNN (11.72 vs 13.29 kt on the same 512 windows) and "
            "than every image-only arm on the full set (Table 2); no paired CI was computed for these differences."),
          P("<b>Probabilistic and longer-lead tests.</b> Analog predictive distributions did not beat quantile "
            "SHIPS-IR on CRPS in LOSO (+0.147 kt [−0.068, +0.366]), and the analog 80% interval was not shown to be "
            "better calibrated (Table 3, comparison 3). A 24 h-history encoder did not help (SHIPS-IR + history "
            "analogs − SHIPS-IR, −0.24 kt [−0.87, +0.47]); a 72 h gain from adding analogs to SHIPS-IR on 2023 "
            "(−0.67 [−1.362, −0.003]) passed only marginally and was not tested out of season.")]

    s += [H("Limitations"),
          P("<b>RI shrinkage.</b> Averaging 50 neighbours pulls extreme changes toward the mean. On the 44 RI test "
            "windows, retrieval errs by 27–30 kt against 23.2 kt for the regression head and 17.0 kt for OFCL; the "
            "overall gain comes from ordinary cases."),
          P("<b>2023 tuning inflation, and how it was caught.</b> Every configuration choice was made on 2023. Several "
            "2023 gains, most clearly the analogs inside SHIPS-IR, vanished in LOSO, and the 2023 regression "
            "baseline had been selected on 2023 itself. Writing the LOSO and test rules before running them, and "
            "reporting six-fold results without 2023, is what separated the robust result (Table 3, comparison 1) "
            "from the tuning-season ones."),
          P("<b>Scope.</b> One training seed per LOSO fold (seed noise of about ±1 kt per fold on the regression "
            "head); 43 test storms, with the primary result driven by the East Pacific; imagery only in the "
            "image arms; ΔI24 is the only lead tested out of season."),
          P("<b>Test storms known beforehand.</b> No network here was trained on a test storm, but eleven of the 43 had "
            "appeared in earlier work: six in developing the recipe arm E reuses, which can only favor arm E, and five in "
            "a later experiment with it. The README names them.")]

    s += [H("Conclusion"),
          P("For a network trained on GOES IR imagery, retrieving its nearest training cases in feature space gave "
            "lower 24 h intensity-change error than its own regression head, on 2023, in every LOSO season and on "
            "the held-out 2024–2025 test years (−1.50 kt [−2.29, −0.78]). The result is about the read-out, not about "
            "beating operational guidance: the image-only arms have higher error than SHIPS-IR and OFCL, "
            "analogs did not improve SHIPS-IR, and retrieval under-forecasts rapid intensification.")]

    s += [H("References")] + [P(r, REF) for r in [
        "[1] F. I. Celik, A. Korkmaz, M. Ozdag, “PDAL: A Geometry-Preserving Loss for CNN-Based Location "
        "Recognition,” in <i>Proc. IEEE IGARSS</i>, 2026.",
        "[2] T. J. Schmit et al., “A closer look at the ABI on the GOES-R series,” <i>Bull. Amer. Meteor. Soc.</i>, "
        "vol. 98, pp. 681–698, 2017.",
        "[3] C. W. Landsea and J. L. Franklin, “Atlantic hurricane database uncertainty and presentation of a new "
        "database format,” <i>Mon. Wea. Rev.</i>, vol. 141, pp. 3576–3592, 2013.",
        "[4] M. DeMaria and J. Kaplan, “A Statistical Hurricane Intensity Prediction Scheme (SHIPS) for the Atlantic "
        "basin,” <i>Wea. Forecasting</i>, vol. 9, pp. 209–220, 1994.",
        "[5] M. DeMaria, M. Mainelli, L. K. Shay, J. A. Knaff, and J. Kaplan, “Further improvements to the "
        "Statistical Hurricane Intensity Prediction Scheme (SHIPS),” <i>Wea. Forecasting</i>, vol. 20, "
        "pp. 531–543, 2005.",
        "[6] K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in <i>Proc. "
        "IEEE CVPR</i>, 2016, pp. 770–778.",
        "[7] J. Kaplan and M. DeMaria, “Large-scale characteristics of rapidly intensifying tropical cyclones in "
        "the North Atlantic basin,” <i>Wea. Forecasting</i>, vol. 18, pp. 1093–1108, 2003.",
        "[8] B. Efron and R. J. Tibshirani, <i>An Introduction to the Bootstrap</i>. Chapman &amp; Hall, 1993.",
    ]]
    return s


def page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("Serif", 10)
    canvas.drawCentredString(letter[0] / 2, 0.6 * inch, str(doc.page))
    canvas.restoreState()


def main():
    doc = SimpleDocTemplate(str(OUT), pagesize=letter, leftMargin=inch, rightMargin=inch, topMargin=inch,
                            bottomMargin=inch, title=TITLE, author="John Azer",
                            subject="Technical report, not peer-reviewed", creator="report/build_report.py")
    doc.build(story(), onFirstPage=page_number, onLaterPages=page_number)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    sys.exit(main())

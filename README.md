# structure-break

Detecting **structural breaks** in univariate time series — my entry for the [CrunchDAO / ADIA Lab Structural Break Challenge](https://hub.crunchdao.com/competitions/structural-break).

<p align="center">
  <a href="https://colab.research.google.com/github/orgkushal/structure-break/blob/main/Structural_Break.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/model-RandomForest-6aa84f" alt="RandomForest">
  <img src="https://img.shields.io/badge/ROC%20AUC-0.678-blue" alt="ROC AUC 0.678">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT"></a>
</p>

## The problem

Each sample is a single time series split at a known **boundary** into a *before* segment (`period = 0`) and an *after* segment (`period = 1`). The task is binary: did the statistical behaviour of the series **change** at the boundary (a structural break, `True`) or not (`False`)? Submissions are ranked by **ROC AUC**, so the model must output a well-calibrated *probability* of a break, not just a label.

This is a classic problem in quantitative finance and econometrics — regime shifts, changes in volatility, or a broken relationship all show up as structural breaks, and catching them early matters for risk and forecasting.

## The data

| | |
|---|---|
| Training series | 10,001 |
| Total observations | ~23.7M rows |
| Series length | 1,258 – 3,478 points (mean ≈ 2,371) |
| Class balance | 29.1% break (`True`) · 70.9% no break (`False`) |
| Columns | `value` (the observation), `period` (0 = before, 1 = after) |

The classes are imbalanced (~2.4:1 toward "no break"), which the model accounts for with balanced class weights. Data is loaded through the `crunch-cli` toolings rather than committed to the repo.

## Approach

The core idea: a structural break is a **difference between the pre-boundary and post-boundary segments**, so instead of modelling the raw series I summarise each segment with a compact set of statistics and let the classifier learn which shifts matter.

**1. Feature engineering.** For each series, the pre (`period = 0`) and post (`period = 1`) segments are each reduced to ~14 statistics:

- Distributional: mean, std, skewness, kurtosis, min, max, median, 25th/75th percentiles, IQR
- Temporal: lag-1 autocorrelation, linear trend slope (`polyfit`)
- Signal: Shannon entropy of the value histogram, FFT spectral energy

The model sees the pre stats, the post stats, and — most importantly — their **differences**, which directly encode "how much did each property change across the boundary?"

**2. Model.** A class-balanced `RandomForestClassifier` (500 trees, `class_weight="balanced"`, `random_state=42`) trained on the per-segment feature table. Random Forest is a strong baseline here: it handles the mixed-scale features without normalisation, is robust to the class imbalance with balanced weights, and gives probability estimates suitable for an AUC metric.

**3. Evaluation.** Local scoring with `sklearn.metrics.roc_auc_score` against the held-out reduced test set.

## Result

**ROC AUC ≈ 0.678** on the local reduced test set — a solid, honest baseline that beats random (0.5) by a clear margin using only hand-crafted summary statistics and a single tree ensemble.

## What's in here

```
structure-break/
├─ Structural_Break.ipynb   # end-to-end: load → EDA → features → train → infer → score
├─ requirements.txt         # Python dependencies
├─ LICENSE                  # MIT
└─ README.md
```

The notebook is organised as: data loading via `crunch-cli` → exploratory plots (individual series with the boundary marked, target balance, series-length distribution, pre/post value distributions) → the `train()` and `infer()` functions in the challenge's expected interface → a local `crunch.test()` run and ROC AUC scoring. Committed cell outputs (plots and tables) let you read the analysis on GitHub without running anything.

## Run it yourself

You need a (free) CrunchDAO account and your own competition token.

```bash
pip install -r requirements.txt

# In the notebook, cell 1 sets up the competition data with YOUR token
# (grab it from the competition's Notebook tab):
#   crunch setup-notebook structural-break <YOUR_CRUNCH_TOKEN>
```

Then run the notebook top to bottom (Colab or Jupyter). `crunch.load_data()` pulls the datasets; `crunch.test()` runs the train/infer loop locally.

> **Note:** never commit your Crunch token. It's a personal credential — the setup line in cell 1 uses a `<YOUR_CRUNCH_TOKEN>` placeholder.

## Honest limitations & next steps

This is a baseline, and there's clear headroom above 0.678:

- **Two-sample tests as features** — Kolmogorov–Smirnov, Mann–Whitney U, and Levene/Bartlett variance tests on pre vs post would give the model direct evidence of a distributional shift, which is exactly what the label encodes.
- **Change-point statistics** — CUSUM, or a Chow test at the boundary, are purpose-built for this and would likely move the needle more than generic summary stats.
- **Gradient boosting** — `lightgbm` is already imported; swapping the Random Forest for a tuned LightGBM (with early stopping and proper CV) is the obvious next model.
- **Normalisation** — many series live on different scales; standardising each segment before computing features would make cross-series comparisons cleaner.
- **Validation rigour** — replace the single local split with stratified k-fold CV to get a trustworthy estimate before tuning.

## License

MIT — see [LICENSE](LICENSE). © 2026 Kushal Mishra.

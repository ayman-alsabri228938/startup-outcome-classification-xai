# Robust and Explainable Machine Learning for Startup Outcome Classification

**A Comparative Evaluation of Data Preprocessing, Feature Engineering, and Temporal Generalizability**

This repository archives the complete, reproducible computational workflow accompanying our manuscript on startup outcome classification (`acquired` vs. `closed`).

## Repository Contents

| File | Description |
| --- | --- |
| `startup_outcome_classification_workflow.ipynb` | Full end-to-end Google Colab workflow (Cells 01–14.5) with outputs cleared for clean version control and web rendering. |
| `requirements.txt` | Verified Python package versions recorded during the primary study execution. |
| `CITATION.cff` | Machine-readable citation metadata for GitHub and Zenodo DOI archival. |
| `LICENSE` | MIT License governing reuse of the source code. |

## Dataset Access and Integrity Verification

The raw dataset is **not** redistributed in this repository to respect upstream data terms. It is publicly available on Kaggle under the **Startup Success Prediction** dataset (`startup data.csv`, 923 raw rows × 49 columns; 922 unique companies after entity-level deduplication).

To guarantee exact input reproducibility, Cell 01 automatically verifies the uploaded CSV file against its expected schema (`923 × 49`) and computes its SHA-256 cryptographic checksum:

```text
Expected filename : startup data.csv
SHA-256 checksum  : 48fb89d773ad5552511f61561a4a3d7f01b94224ecfaaec40dd719b6db1d998c
Random seed       : 42
```

## Computational Workflow Overview

The notebook is organized into sequential, self-auditing research stages with intermediate checkpoint/recovery cells (`07.5`–`14.5`) designed for long Google Colab sessions:

1. **Cell 01 — Dataset Loading, Validation, and Environment Setup:** Schema checks, SHA-256 hashing, target consistency (`labels` vs. `status`), duplicate audit, missingness profiling, and runtime environment logging.
2. **Cell 02 — Data Preprocessing and Feature Engineering:** Entity-level deduplication (`n = 922`), temporal anomaly auditing and masking, structural missingness indicator (`has_milestones`), IQR outlier assessment, `log1p` transformations, and domain feature engineering across five feature scenarios (`S0_Basic` through `S4_Top500_Sensitivity`).
3. **Cell 03 — Post-Processing Exploratory Data Analysis:** Feature distribution verification and engineering diagnostics.
4. **Cell 04 — Experimental Design & Leakage-Aware Pipelines:** Frozen cross-validation and temporal validation splits with strict in-fold preprocessing pipelines.
5. **Cell 05 — Feature Selection & Redundancy Control:** Leakage-safe selection protocols and baseline preparation.
6. **Cell 06 — Baseline Machine Learning Benchmark:** Nested cross-validation evaluation of baseline classifiers.
7. **Cell 07 — Advanced Machine Learning Benchmark:** Boosting (`XGBoost`, `LightGBM`, `CatBoost`) and ensemble model families.
8. **Cell 08 — Nested Hyperparameter Optimization:** Systematic nested hyperparameter search and configuration comparison.
9. **Cell 09 — Comparative Preprocessing & Class Weighting Evaluation:** Controlled evaluation of preprocessing and imbalance strategies.
10. **Cell 10 — Temporal Generalizability & Robustness Analysis:** Forward-chaining temporal evaluation across founding-year cohorts.
11. **Cell 11 — Probability Calibration & Decision Threshold Optimization:** Post-hoc probability calibration and operating threshold analysis.
12. **Cell 12 — Explainable AI (SHAP & Permutation Importance):** Global and local interpretability across verified model refits.
13. **Cell 13 — Feature Ablation & Robustness Analysis:** Systematic feature ablation and stress testing.
14. **Cell 14 (V2) — Statistical Performance Comparison & Uncertainty Quantification:** Paired effect estimation, bootstrap confidence intervals, exact McNemar tests, and Holm multiple-testing corrections.
15. **Cells 07.5–14.5 — Checkpoint Backup & Session Recovery:** Optional Google Drive backup/restore utilities for resuming long Colab runs without re-executing earlier stages.

## Software Environment

Primary experiments were executed in Google Colab under **Python 3.13.18** with the following verified package versions (see `requirements.txt`):

- `numpy==2.4.6`
- `pandas==2.2.3`
- `scipy==1.16.3`
- `scikit-learn==1.6.1`
- `xgboost==3.4.1`
- `lightgbm==4.6.0`
- `catboost==1.2.10`
- `shap==0.54.1`
- `matplotlib==3.10.0`
- `joblib==1.6.0`
- `threadpoolctl==3.8.0`
- `numba==0.64.0`

## How to Run in Google Colab

1. Download `startup data.csv` from the Startup Success Prediction dataset on Kaggle.
2. Open `startup_outcome_classification_workflow.ipynb` in [Google Colab](https://colab.research.google.com/).
3. Install `catboost==1.2.10` (included in the dependency cell or via `pip install -r requirements.txt`).
4. Execute **Cell 01** and upload `startup data.csv` when prompted by the Colab file picker.
5. Run Cells **02–14** sequentially.
   - *Note on Drive checkpoints:* Cells `07.5`–`14.5` mount Google Drive (`/content/drive/MyDrive/Startup_Research_Backup`) to save and restore intermediate checkpoints across Colab timeouts. Ensure you have sufficient Google Drive space or skip restore steps if running continuously in a single session.

## Citation

If you use this workflow or code, please cite the accompanying manuscript and the archived software release:

> *(Insert Zenodo DOI badge and full citation after creating the first GitHub Release linked to Zenodo.)*

## License

This project's source code is released under the MIT License — see the `LICENSE` file for details.

# Telco Churn Prediction: MLOps Lifecycle

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![MLflow](https://img.shields.io/badge/MLflow-3.0%2B-orange)
![Optuna](https://img.shields.io/badge/Optuna-3.5%2B-green)

> **Reproducibility:** Install the dependencies, provide the dataset locally, and run all notebook cells. The notebook is committed with cleared outputs.

## Project goal

Build a churn-prediction workflow that treats the model registry as a governance gate: compare baseline models, tune a challenger, require improvement beyond observed fold variability, and serve through a registry alias.

## Reported results

- **Baseline PR-AUC:** 0.661 ± 0.023 (5-fold cross-validation)
- **Optuna best PR-AUC:** 0.663 (+0.002 over baseline)
- **Governance decision:** REJECTED. The reported gain is below the baseline fold standard deviation, so the challenger is not promoted.
- **Serving proof:** Inference resolves the `@champion` alias at load time. Changing the alias target does not require changing notebook code.

These are the project’s reported run results. The committed notebook has no saved outputs; rerun it to reproduce the experiment in your MLflow environment.

## Architecture highlights

- **Run discovery:** Uses MLflow experiment searches to locate the latest baseline and Optuna runs rather than embedding run IDs.
- **Noise-aware governance:** Promotes the challenger only when its PR-AUC gain exceeds the baseline’s cross-validation standard deviation.
- **Model-flavor-safe serving:** Loads the registry alias through MLflow’s generic PyFunc interface, rather than assuming a specific model flavor.
- **Signature enforcement:** Logs registered models with inferred signatures and input examples.

## Repository

- [`TelcoChurn.ipynb`](./TelcoChurn.ipynb) — data preparation, baseline evaluation, tuning, registry governance, and serving verification.
- [`requirements.txt`](./requirements.txt) — Python dependencies.

## Run it

1. Use Python 3.10 or newer and install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

2. Download the [Telco Customer Churn dataset from Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and place `WA_Fn-UseC_-Telco-Customer-Churn.csv` at `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`. The dataset is not included in this repository.
3. Configure `MLFLOW_TRACKING_URI` if your MLflow tracking server is not the local default. Do not put credentials in the notebook or commit them; use your environment’s secret manager or environment variables.
4. Open `TelcoChurn.ipynb` and run all cells. The workflow performs five-fold cross-validation and 50 Optuna trials, so a full run may take a while.

The notebook creates/uses the `Telco_Churn_Data` MLflow experiment and registers the baseline and challenger under `telco_churn_lgbm_model`.

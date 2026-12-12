# Machine-Learning Framework for Healthcare Insurance Claims Prediction with XAI

This project develops and compares machine-learning models that predict healthcare insurance claim payments using demographic, clinical, and insurance-related features. It also includes a two-stage prediction approach and model interpretability analysis with SHAP and LIME.

The complete workflow is implemented in Jupyter notebooks under [`src/notebooks/`](src/notebooks/), with processed data, trained models, metrics, and figures generated under [`src/`](src/).

## Key Features

- Data cleaning, preprocessing, and exploratory data analysis
- Feature selection and train/validation/test splitting
- Baseline ML models: linear regression, SVR, random forest, gradient boosting, and XGBoost
- Two-stage modeling that separates claim occurrence from claim amount
- Artificial neural network (ANN) models
- Hyperparameter tuning and cross-validation
- Model interpretability using SHAP and LIME
- Publication-ready figures saved in PNG and PDF formats

## Results Summary

The test data contain 15,000 observations. The reported metrics come from the generated output CSV files.

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| ANN (two-stage) | 630.09 | 1271.03 | 0.704 |
| Random Forest (two-stage) | 632.24 | 1268.69 | 0.705 |
| Gradient Boosting (two-stage) | 632.36 | 1269.69 | 0.704 |
| Gradient Boosting (single-stage) | 639.71 | 1275.98 | 0.701 |
| Random Forest (single-stage) | 634.95 | 1283.74 | 0.698 |
| XGBoost (two-stage) | 632.59 | 1288.36 | 0.696 |

The ANN two-stage model has the lowest MAE in the generated leaderboard, while the random forest two-stage model has the lowest RMSE. Two-stage models generally outperform their single-stage counterparts on this dataset.

## Repository Structure

```text
.
|-- requirements.txt
|-- src/
|   |-- data/
|   |   |-- medical_insurance.csv
|   |   |-- processed_claims.csv
|   |   `-- splits/
|   |-- models/
|   |-- notebooks/
|   `-- outputs/
`-- README.md
```

- `src/data/medical_insurance.csv`: original 100,000-row dataset with 54 columns
- `src/data/processed_claims.csv`: processed dataset containing 18 selected features and `total_claims_paid`
- `src/data/splits/`: train, validation, and test feature/target splits
- `src/models/`: serialized baseline models, ANN, and scaling object
- `src/notebooks/`: end-to-end analysis notebooks
- `src/outputs/`: metrics, predictions, parameters, feature rankings, SHAP values, and figures

## Notebook Workflow

Run the notebooks in numerical order:

1. [`01_data_preprocessing.ipynb`](src/notebooks/01_data_preprocessing.ipynb)  
   Loads the raw dataset, examines distributions and correlations, performs preprocessing, and creates the processed dataset.

2. [`02_feature_engineering_split.ipynb`](src/notebooks/02_feature_engineering_split.ipynb)  
   Selects features, handles scaling and feature leakage concerns, and creates deterministic train/validation/test splits with a seed of 42.

3. [`03a_ml_baseline.ipynb`](src/notebooks/03a_ml_baseline.ipynb)  
   Trains and tunes linear regression, SVR, random forest, gradient boosting, and XGBoost baseline models.

4. [`03b_two_stage_model.ipynb`](src/notebooks/03b_two_stage_model.ipynb)  
   Builds a classifier/regressor pipeline: stage 1 estimates whether a claim occurs, and stage 2 estimates the claim amount for positive claims.

5. [`04_ann.ipynb`](src/notebooks/04_ann.ipynb)  
   Trains single-stage and two-stage ANN models and compares them with the ML baselines.

6. [`05_xai.ipynb`](src/notebooks/05_xai.ipynb)  
   Computes SHAP and LIME explanations and compares feature importance and local explanation behavior.

## Data Split

The feature-engineering notebook uses:

- Random seed: `42`
- Training set: 69,999 rows
- Validation set: 15,001 rows
- Test set: 15,000 rows
- Target: `total_claims_paid`
- Quantile clipping: `0.001` to `0.999`

The 18 selected features include annual premium, recent visits and hospitalizations, chronic-condition indicators, risk score, blood pressure, HbA1c, medication count, age, and whether a major procedure occurred.

## Setup

Python 3.10 or later is recommended.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name insurance-project --display-name "Python (Insurance Project)"
```

Launch Jupyter:

```powershell
jupyter notebook
```

Open the notebooks under `src/notebooks/` and select the `Python (Insurance Project)` kernel if it is not selected automatically.

## Re-running the Analysis

Run the notebooks from `01_data_preprocessing.ipynb` through `05_xai.ipynb`. Generated results will be written to `src/outputs/`, and trained objects will be written to `src/models/`.

Key dependencies include pandas, NumPy, scikit-learn, XGBoost, TensorFlow, SHAP, LIME, matplotlib, seaborn, and Jupyter.

## Interpretability

The XAI notebook compares SHAP and LIME explanations for the trained models. It produces:

- Global SHAP feature importance
- SHAP beeswarm and dependence plots
- LIME local feature importance
- SHAP-versus-LIME agreement metrics
- SHAP and LIME values for selected local predictions

## License

No license file is currently present in this repository.

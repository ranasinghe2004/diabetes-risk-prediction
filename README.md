# Diabetes Risk Prediction (3-class) - BRFSS 2015

Predicts **No Diabetes / Prediabetes / Diabetes** from 21 health-survey indicators
and compares six model families with stratified cross-validation.

## Dataset
CDC BRFSS 2015, "Diabetes Health Indicators" (Kaggle). 253,680 rows, 229,781 after removing duplicates.
Download `diabetes_012_health_indicators_BRFSS2015.csv` and place it next to the notebook (or in `data/`).

## Approach
- Stratified 80/20 train/test split; the test set is used only for final reporting.
- Scaling and SMOTE live inside pipelines, so they are fitted on training folds only (no leakage).
- 6 model families x 4-6 varieties each (class weights, SMOTE, GridSearchCV / RandomizedSearchCV).
- Model choice by CV macro-F1, because 83% of rows are "No Diabetes" and accuracy is misleading.
- Final step: class-weighted decision rule tuned on a validation split, then a Gradio demo app.

## Results (test set, best variety per model by CV macro-F1)
| Model | Macro-F1 | Prediabetes recall | Diabetes recall |
| --- | --- | --- | --- |
| LinearSVC | 0.449 | 0.003 | 0.475 |
| Random Forest | 0.444 | 0.058 | 0.696 |
| Decision Tree | 0.440 | 0.000 | 0.445 |
| LightGBM | 0.432 | 0.151 | 0.685 |
| XGBoost | 0.429 | 0.000 | 0.303 |
| Logistic Regression | 0.426 | 0.302 | 0.593 |

Per-variety results are in `results/*_varieties.csv`.

## Limitations
- Prediabetes is only 2% of the data; its precision stays between 0.03 and 0.11 for every model.
- Survey answers only; no lab values (HbA1c, glucose).
- Educational project, **not** a medical diagnosis tool.

## Run it
    pip install -r requirements.txt
    jupyter notebook diabetes_risk_prediction.ipynb

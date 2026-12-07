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

## Results (test set, after class-weight tuning on a validation split)
| Model | Val macro-F1 | Test macro-F1 | Prediabetes recall | Diabetes recall |
| --- | --- | --- | --- | --- |
| **LightGBM (selected)** | 0.458 | 0.465 | 0.077 | 0.542 |
| XGBoost | 0.458 | 0.466 | 0.048 | 0.495 |
| Random Forest | 0.455 | 0.459 | 0.042 | 0.485 |
| Decision Tree | 0.454 | 0.461 | 0.046 | 0.536 |
| LinearSVC (calibrated) | 0.452 | 0.460 | 0.067 | 0.479 |
| Logistic Regression | 0.452 | 0.460 | 0.039 | 0.519 |

All six models land within about 0.007 macro-F1 of each other, so the differences between them are small.
Per-variety results before this step are in results/*_varieties.csv.

## Final model
**LightGBM** with a class-weighted decision rule (weights No/Pre/Diab = 1 / 17.62 / 2.76), selected on
validation macro-F1 (tied with XGBoost at 0.458). Test: accuracy 0.777, macro-F1 0.465,
Diabetes recall 0.54, Prediabetes recall 0.08 (precision 0.05).

## Limitations
- Prediabetes is only 2% of the data; even after class-weight tuning its precision is about 0.05 for every model.
- Survey answers only; no lab values (HbA1c, glucose).
- Educational project, **not** a medical diagnosis tool.

## Run it
    pip install -r requirements.txt
    jupyter notebook diabetes_risk_prediction.ipynb

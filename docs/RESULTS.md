# Results and experiment notes

## Headline result

| Model | Accuracy | ROC-AUC | Precision (ADHD) | Recall (ADHD) |
|---|---:|---:|---:|---:|
| XGBoost (RFECV + SMOTE) | **0.867** | **0.950** | 0.89 | 0.83 |

The XGBoost model was evaluated on a 60-sample hold-out split (31 healthy, 29 ADHD). The full
classification report is in `notebooks/02_model_performance.ipynb` (cell outputs were cleared in the
restructured repository; the numbers are reproduced here).

## All recorded experiments

The notebooks explore several models and resampling strategies. Metrics are copied from the
notebook outputs as recorded during development.

| Notebook | Model | Accuracy | ROC-AUC | Notes |
|---|---|---:|---:|---|
| 02 | XGBoost | 0.867 | 0.950 | RFECV + SMOTE, 100 features |
| 02 | SVM | 0.592 | 0.486 | BayesSearch, RBF, SMOTE |
| 03 | Logistic Regression | 0.510 | — | BayesSearch, SMOTE |
| 03 | Logistic Regression | 0.421 | — | GridSearch, undersampled majority |
| 03 | SVM | 0.605 | 0.669 | BayesSearch, undersampled majority |
| 03 | SVM | 0.653 | 0.732 | BayesSearch, SMOTE |
| 03 | XGBoost | 0.867 | — | RFE (15 features) + BayesSearch |

The experiments differ in split size, resampling and feature selection, so the table is **not** a
controlled model comparison.

## Metric provenance

- Accuracy, ROC-AUC and classification reports come from the saved notebook outputs.
- Confusion matrices and ROC curves are archived in `results/figures/`.
- `models/best_params.txt` contains the tuned XGBoost parameters.

## Methodological caveat

In `02_model_performance.ipynb`, SMOTE and RFECV are applied to the full dataset **before** the
train/test split. This leaks information across the split and can inflate the hold-out score. The
clean approach is:

1. Split subjects/sessions into train and test first.
2. Fit SMOTE, scalers and feature selectors on the training fold only.
3. Transform the test set with the fitted objects.
4. Report cross-validated metrics with grouped splits if multiple sessions belong to one subject.

The original notebooks are retained for provenance. New experiments should follow the leakage-safe
order above.

## Model artifact and selected features

`models/adhd_xgboost.joblib` is a bare `XGBClassifier` with `n_features_in_ = 100`.
`models/selected_features.json` stores the ordered list of the 100 feature columns selected by
RFECV. The list was recovered by rerunning the documented RFECV procedure (SMOTE + scaling +
`RFECV(cv=3)`), then verified by running the saved artifact on the same split: it reproduces the
recorded **0.867 accuracy / 0.950 ROC-AUC**.

To apply the model to the full 365-column table, select the columns in
`models/selected_features.json` in that order, then call `predict_proba`. The helper
`adhd_classification.predict.predict_frame` does this automatically.

For a fully self-contained deployment bundle, save the scaler and selector together with the
classifier (for example as a scikit-learn `Pipeline`).

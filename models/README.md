# Models

| File | Description |
|---|---|
| `adhd_xgboost.joblib` | Tuned XGBoost classifier (`n_features_in_ = 100`) |
| `selected_features.json` | Ordered RFECV feature list used by the model |
| `best_params.txt` | Hyperparameters selected by Optuna |

## Loading

```python
import joblib

model = joblib.load("models/adhd_xgboost.joblib")
print(model.n_features_in_)  # 100
print(model.classes_)        # [0 1]
```

## Feature selection

The model expects **100 ordered features** selected by RFECV from the 364-column table. The order
is stored in `selected_features.json`; `adhd_classification.predict.predict_frame` selects the
columns automatically.

```python
import pandas as pd
from adhd_classification.data import load_dataset
from adhd_classification.predict import predict_frame

frame = load_dataset()
predictions = predict_frame(frame.iloc[[0]])
print(predictions)
```

The selected list reproduces the original notebook score with the saved artifact
(0.867 accuracy / 0.950 ROC-AUC on the recorded split). For a deployment bundle, save the scaler
and selector with the classifier as a `Pipeline`.

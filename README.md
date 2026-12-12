# ADHD EEG Classification

Resting-state EEG classification of ADHD vs. healthy controls using spectral, entropy,
fractal, Hjorth and wavelet features with XGBoost.

<p align="center">
  <img src="results/figures/06_xgboost_roc_curve.png" alt="XGBoost ROC curve" width="420">
</p>

<p align="center">
  <b>XGBoost:</b> 86.7% accuracy · 0.950 ROC-AUC on the held-out split used in the original notebook
</p>

---

## Overview

This repository contains the code, notebooks, processed feature tables and trained model for a
binary EEG classification project: **ADHD vs. healthy control**. Each subject contributes two
resting-state recordings — **eyes closed (EC)** and **eyes open (EO)** — and the model is trained on
features extracted from 26 scalp EEG channels.

The project covers the full workflow:

1. **Preprocessing** — BrainVision/EDF loading, cropping, band-pass and notch filtering, average
   re-referencing, channel typing and ICA-based artifact removal.
2. **Feature extraction** — 14 features per EEG channel (band power, ratios, entropy, fractal
   dimension, Hjorth mobility, Hurst exponent and wavelet energy).
3. **Modelling** — class-imbalance handling, feature scaling, recursive feature elimination and
   XGBoost/SVM/Logistic Regression experiments.
4. **Evaluation** — confusion matrices, ROC curves, accuracy, ROC-AUC and classification reports.

> **Research use only.** This is not a clinical diagnostic tool. See [Limitations](#limitations).

---

## Results

The numbers below are taken from the original notebooks. They use different splits and resampling
strategies, so treat them as **internal experiments**, not a controlled benchmark.

| Model | Accuracy | ROC-AUC | Notes |
|---|---:|---:|---|
| **XGBoost** | **0.867** | **0.950** | RFECV + SMOTE, 100 selected features |
| XGBoost (RFE + BayesSearch) | 0.867 | — | 15 features, Bayesian hyperparameter search |
| SVM (SMOTE + BayesSearch) | 0.653 | 0.732 | Sigmoid kernel |
| SVM (undersampled + BayesSearch) | 0.605 | 0.669 | Majority-class undersampling |
| SVM (SMOTE + BayesSearch) | 0.592 | 0.486 | RBF kernel, small test split |
| Logistic Regression (BayesSearch) | 0.510 | — | SMOTE, `liblinear` |
| Logistic Regression (grid search) | 0.421 | — | Undersampled majority class |

The XGBoost model is the one saved in [`models/adhd_xgboost.joblib`](models/adhd_xgboost.joblib).
Its tuned hyperparameters are recorded in [`models/best_params.txt`](models/best_params.txt).

<p align="center">
  <img src="results/figures/05_xgboost_confusion_matrix.png" alt="XGBoost confusion matrix" width="360">
  <img src="results/figures/07_svm_confusion_matrix.png" alt="SVM confusion matrix" width="360">
</p>

---

## Dataset

| Item | Value |
|---|---|
| Subjects | 122 (75 ADHD, 47 healthy control) |
| Recordings | 244 sessions (one EC and one EO per subject) |
| EEG channels | 26: Fp1, Fp2, F7, F3, Fz, F4, F8, FC3, FCz, FC4, T7, C3, Cz, C4, T8, CP3, CPz, CP4, P7, P3, Pz, P4, P8, O1, Oz, O2 |
| Sampling rate | 500 Hz |
| Recording length | ~120 s per session |
| Line noise | 50 Hz |
| Features per channel | 14 |
| Total model features | 364 + `ECEO` session flag |
| Target | `ADHD` (1 = ADHD, 0 = healthy) |

### Feature families

Each channel contributes:

- **Amplitude / distribution** — mean, skewness, kurtosis
- **Frequency-domain** — delta (0.5–4 Hz), theta (4–8 Hz), alpha (8–13 Hz), beta (13–30 Hz) power,
  and theta/beta ratio (TBR)
- **Non-linear / complexity** — Katz fractal dimension, Hurst exponent, Hjorth mobility,
  approximate entropy
- **Time-frequency** — wavelet energy at levels 1 and 3

The processed tables are in [`data/processed/`](data/processed), and a de-identified sample
recording is in [`data/sample/`](data/sample). See [`docs/DATASET.md`](docs/DATASET.md) for the
column dictionary.

---

## Repository structure

```text
ADHD-classification/
├── app.py                         # optional Gradio demo
├── data/
│   ├── processed/                 # feature tables used for modelling
│   │   ├── adhd_features_ec.csv
│   │   ├── adhd_features_eo.csv
│   │   ├── healthy_features_ec.csv
│   │   ├── healthy_features_eo.csv
│   │   └── combined_features_ec_eo.csv
│   ├── sample/                    # one de-identified BrainVision recording
│   └── interim/                   # generated preprocessed files (git-ignored)
├── docs/
│   ├── DATASET.md                 # data dictionary and feature definitions
│   └── RESULTS.md                 # experiment notes and metric provenance
├── models/
│   ├── adhd_xgboost.joblib        # trained XGBoost classifier
│   ├── selected_features.json     # ordered RFECV feature list
│   └── best_params.txt            # tuned hyperparameters
├── notebooks/
│   ├── 01_preprocessing.ipynb
│   ├── 02_model_performance.ipynb
│   ├── 03_model_testing.ipynb
│   └── 04_pre_vs_post.ipynb
├── results/
│   └── figures/                   # confusion matrices, ROC curves, EEG/PSD plots
├── scripts/                       # command-line helpers
├── src/adhd_classification/       # reusable Python package
│   ├── config.py
│   ├── data.py
│   ├── evaluation.py
│   └── preprocessing.py
├── tests/                         # pytest smoke tests
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Getting started

### 1. Create an environment

Python **3.10–3.12** is recommended (the notebooks were developed on Python 3.13, but the pinned
scientific stack is tested on 3.11).

```bash
git clone https://github.com/cobblecop/ADHD-classification-.git
cd ADHD-classification-

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip install -e .
```

If you use [`uv`](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.11
uv pip install -r requirements.txt
uv pip install -e .
```

### 2. Explore the notebooks

```bash
jupyter lab
```

Open the notebooks in order:

1. [`01_preprocessing.ipynb`](notebooks/01_preprocessing.ipynb) — clean raw EEG.
2. [`02_model_performance.ipynb`](notebooks/02_model_performance.ipynb) — XGBoost and SVM models.
3. [`03_model_testing.ipynb`](notebooks/03_model_testing.ipynb) — Logistic Regression / SVM /
   XGBoost comparisons.
4. [`04_pre_vs_post.ipynb`](notebooks/04_pre_vs_post.ipynb) — before/after preprocessing plots.

The notebooks read from `../data/processed/` and `../data/sample/`, so launch Jupyter from the
repository root and open the `notebooks/` folder.

### 3. Run the tests

```bash
pytest -q
```

### 4. Optional demo app

```bash
python app.py
```

The demo accepts a processed feature CSV (one row per session) and is **not** a validated clinical
interface. See [`app.py`](app.py) for the expected input format.

### 5. Score a feature CSV from the command line

```bash
python scripts/predict.py data/processed/combined_features_ec_eo.csv -o results/predictions.csv
```

The script selects the 100 columns listed in `models/selected_features.json` and writes a
`prediction`, `label` and `probability_adhd` column per row.

---

## Modelling details

The strongest model is an XGBoost classifier trained on the top **100 features** selected by
`RFECV` (3-fold, accuracy scoring) after SMOTE balancing and standardisation. The tuned
hyperparameters are:

```text
n_estimators=482, max_depth=3, learning_rate=0.1394, subsample=0.5729,
colsample_bytree=0.9878, gamma=0.01394, reg_lambda=2.4184, reg_alpha=0.0100
```

The original experiment applied SMOTE and RFECV **before** the train/test split. That can inflate
the reported score. The refactored code in `src/` and the notebooks keep the original numbers for
provenance; if you retrain, split first, then fit SMOTE/scalers/selectors inside the training fold.

### Model artifact

`models/adhd_xgboost.joblib` is a bare `XGBClassifier` with `n_features_in_ = 100`.
`models/selected_features.json` stores the ordered list of the 100 columns selected by RFECV, so
the model can be applied to the full processed feature table (for example via
`scripts/predict.py`). The selection was recovered by rerunning the documented RFECV procedure and
verified by reproducing the original notebook metrics with the saved artifact
(0.867 accuracy / 0.950 ROC-AUC).

---

## Limitations

- **Small, single-dataset study.** 122 subjects is enough for a class project but not for a
  generalisable clinical claim.
- **No external validation.** All metrics are from internal splits of the same cohort.
- **Possible leakage in the original notebooks.** SMOTE/RFECV were run before splitting in some
  experiments; the reported XGBoost score should be treated as an optimistic internal benchmark.
- **No demographic or clinical covariates.** Age, sex, medication status and comorbidity are not
  modelled.
- **Feature-extraction provenance.** The processed CSVs are included, but the original
  feature-extraction notebook was empty in the repository. The feature schema and preprocessing
  steps are documented in `docs/DATASET.md`; re-extracting features from raw EEG requires
  implementing the 14 functions per channel.
- **Not a medical device.** Do not use this code for diagnosis, treatment or triage.

---

## Data and privacy

The repository includes one de-identified sample BrainVision recording (`sub-88015117`) so the
preprocessing code can be exercised without distributing the full dataset. The full raw EEG
recordings are **not** included. If you adapt this project to clinical data, follow the relevant
ethics approval, consent and data-protection requirements; do not commit identifiable EEG,
subject metadata or clinical labels to a public repository.

---

## Citation

If you use this work, please cite the associated paper:

> Noel S., Geetha R., Hayath S., Shahbuddin S., Syngkli R. R.
> “Electroencephalography-based Attention Deficit Hyperactivity Disorder Detection using Multiple
> Machine Learning Techniques.” *Grenze International Journal of Engineering and Technology
> (GIJET)*, 11(2), 5054–5062, 2021. Scopus-indexed.

## Acknowledgements

- iBrians — Centre for Precision Neuro-Psychiatry, Bengaluru, for the research environment and
  clinical guidance.
- Dr. Nagraj Halemani for supervision of the EEG/ADHD work.
- Brainclinics Foundation for the sample BrainVision recording metadata.

## License

No license file is currently included. Add a license before redistributing the code or the
processed data.

# Notebooks

Run from the repository root with `jupyter lab`, then open this folder. The notebooks use paths
relative to `notebooks/` (`../data/processed/...`, `../data/sample/...`).

| Notebook | Purpose |
|---|---|
| `01_preprocessing.ipynb` | Load BrainVision EEG, crop/filter/re-reference, run ICA, export cleaned recordings |
| `02_model_performance.ipynb` | XGBoost and SVM experiments on the combined EC/EO feature table |
| `03_model_testing.ipynb` | Logistic Regression, SVM and XGBoost comparisons with different resampling strategies |
| `04_pre_vs_post.ipynb` | Visual before/after comparison of raw and preprocessed EEG |

## Notes

- `01_preprocessing.ipynb` expects a BIDS-like layout under `data/sample/` and writes cleaned
  recordings to `data/interim/preprocessed/`.
- `02_*` and `03_*` read `data/processed/combined_features_ec_eo.csv`.
- Notebook outputs were cleared during the restructure. The saved figures in `results/figures/` and
  the metrics in `docs/RESULTS.md` preserve the original results.
- The original feature-extraction notebook was empty in the repository. See
  `docs/DATASET.md` for the feature schema and provenance note.

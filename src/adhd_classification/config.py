"""Project paths and constants."""

from __future__ import annotations

from pathlib import Path

# src/adhd_classification/config.py -> repository root
ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLE_DIR = DATA_DIR / "sample"
INTERIM_DIR = DATA_DIR / "interim"

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

DEFAULT_DATASET = PROCESSED_DIR / "combined_features_ec_eo.csv"
DEFAULT_MODEL = MODELS_DIR / "adhd_xgboost.joblib"
DEFAULT_SELECTED_FEATURES = MODELS_DIR / "selected_features.json"

TARGET_COLUMN = "ADHD"
SESSION_COLUMN = "ECEO"

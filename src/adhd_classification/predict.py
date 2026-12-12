"""Inference helpers for the saved ADHD model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd

from .config import DEFAULT_MODEL, DEFAULT_SELECTED_FEATURES


def load_model(path: str | Path = DEFAULT_MODEL):
    """Load the trained classifier."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")
    return joblib.load(path)


def load_selected_features(path: str | Path = DEFAULT_SELECTED_FEATURES) -> list[str] | None:
    """Load the ordered list of selected feature names, if it exists."""
    path = Path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text())


def prepare_features(
    frame: pd.DataFrame,
    model,
    selected_features: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Select and validate the columns expected by ``model``."""
    expected = int(getattr(model, "n_features_in_", 0))

    if selected_features is None:
        selected_features = load_selected_features()

    if selected_features is not None:
        missing = [name for name in selected_features if name not in frame.columns]
        if missing:
            raise ValueError(f"Missing selected features: {', '.join(missing[:8])}")
        frame = frame.loc[:, list(selected_features)]
    elif expected and frame.shape[1] != expected:
        raise ValueError(
            f"Model expects {expected} features but received {frame.shape[1]}. "
            "Provide models/selected_features.json or a feature table with the "
            "training column order."
        )

    if expected and frame.shape[1] != expected:
        raise ValueError(
            f"Model expects {expected} features but received {frame.shape[1]}"
        )
    if frame.isna().any().any():
        raise ValueError("Input contains missing values")
    return frame


def predict_frame(
    frame: pd.DataFrame,
    model=None,
    selected_features: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Predict label and probability for each row of a feature table."""
    model = model or load_model()
    features = prepare_features(frame, model, selected_features)
    probabilities = model.predict_proba(features)[:, 1]
    labels = (probabilities >= 0.5).astype(int)
    return pd.DataFrame(
        {
            "prediction": labels,
            "label": np.where(labels == 1, "ADHD", "Healthy"),
            "probability_adhd": probabilities,
        },
        index=frame.index,
    )


def predict_csv(
    path: str | Path,
    model=None,
    selected_features: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Predict from a CSV containing one or more feature rows."""
    frame = pd.read_csv(path)
    return predict_frame(frame, model=model, selected_features=selected_features)

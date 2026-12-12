"""Loading and validating the processed EEG feature tables."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from .config import DEFAULT_DATASET, SESSION_COLUMN, TARGET_COLUMN

CHANNELS: tuple[str, ...] = (
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
    "FC3", "FCz", "FC4", "T7", "C3", "Cz", "C4",
    "T8", "CP3", "CPz", "CP4", "P7", "P3", "Pz",
    "P4", "P8", "O1", "Oz", "O2",
)

FEATURE_SUFFIXES: tuple[str, ...] = (
    "mean",
    "kurtosis",
    "skew",
    "katz_fd",
    "delta_power",
    "theta_power",
    "alpha_power",
    "beta_power",
    "TBR",
    "hurst",
    "hjorth_mobility",
    "approx_entropy",
    "wavelet_energy_L1",
    "wavelet_energy_L3",
)

FEATURE_COLUMNS: tuple[str, ...] = tuple(
    f"{channel}_{suffix}" for channel in CHANNELS for suffix in FEATURE_SUFFIXES
)

MODEL_FEATURE_COLUMNS: tuple[str, ...] = FEATURE_COLUMNS + (SESSION_COLUMN,)
REQUIRED_COLUMNS: tuple[str, ...] = MODEL_FEATURE_COLUMNS + (TARGET_COLUMN,)


def load_dataset(path: str | Path = DEFAULT_DATASET, validate: bool = True) -> pd.DataFrame:
    """Load a processed feature table, validating its schema by default."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Run the notebooks or download the processed tables."
        )

    frame = pd.read_csv(path)
    if validate:
        validate_dataset(frame)
    return frame


def validate_dataset(frame: pd.DataFrame) -> None:
    """Raise a clear error if the table does not match the expected schema."""
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        preview = ", ".join(missing[:8])
        suffix = "..." if len(missing) > 8 else ""
        raise ValueError(f"Missing required columns: {preview}{suffix}")

    if frame.loc[:, list(FEATURE_COLUMNS)].isna().any().any():
        raise ValueError("Feature columns contain missing values")

    labels = set(frame[TARGET_COLUMN].dropna().unique())
    if not labels.issubset({0, 1}):
        raise ValueError(f"{TARGET_COLUMN} must contain only 0/1, found {sorted(labels)}")

    if SESSION_COLUMN in frame.columns:
        sessions = set(frame[SESSION_COLUMN].dropna().unique())
        if not sessions.issubset({0, 1}):
            raise ValueError(
                f"{SESSION_COLUMN} must contain only 0/1, found {sorted(sessions)}"
            )


def split_features_target(
    frame: pd.DataFrame, *, include_session: bool = True
) -> tuple[pd.DataFrame, pd.Series]:
    """Return the model-ready feature matrix and the binary target.

    The original experiments included the ``ECEO`` session flag as an input,
    so it is kept by default when present.
    """
    columns = MODEL_FEATURE_COLUMNS if include_session else FEATURE_COLUMNS
    available = [column for column in columns if column in frame.columns]
    return frame.loc[:, available].copy(), frame[TARGET_COLUMN].copy()


def summary(frame: pd.DataFrame) -> dict[str, object]:
    """Return a small, JSON-serialisable dataset summary."""
    result: dict[str, object] = {
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "features": len(FEATURE_COLUMNS),
        "model_inputs": len(MODEL_FEATURE_COLUMNS),
        "labels": {int(k): int(v) for k, v in frame[TARGET_COLUMN].value_counts().items()},
    }
    if SESSION_COLUMN in frame.columns:
        result["sessions"] = {
            int(k): int(v) for k, v in frame[SESSION_COLUMN].value_counts().items()
        }
    return result


def feature_columns_present(columns: Iterable[str]) -> bool:
    """Return True when every expected feature column is present."""
    columns = set(columns)
    return all(column in columns for column in FEATURE_COLUMNS)

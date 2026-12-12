from adhd_classification.config import DEFAULT_DATASET, SAMPLE_DIR
from adhd_classification.data import (
    FEATURE_COLUMNS,
    SESSION_COLUMN,
    TARGET_COLUMN,
    load_dataset,
    split_features_target,
    summary,
)


def test_combined_dataset_schema():
    frame = load_dataset()
    assert frame.shape == (244, 366)
    assert len(FEATURE_COLUMNS) == 364
    assert not frame.loc[:, list(FEATURE_COLUMNS)].isna().any().any()
    assert set(frame[TARGET_COLUMN].unique()) == {0, 1}


def test_dataset_summary():
    result = summary(load_dataset())
    assert result["rows"] == 244
    assert result["features"] == 364
    assert result["model_inputs"] == 365
    assert result["labels"] == {1: 150, 0: 94}
    assert result["sessions"] == {0: 122, 1: 122}


def test_split_features_target():
    features, target = split_features_target(load_dataset())
    assert features.shape == (244, 365)
    assert target.shape == (244,)
    assert set(target.unique()) == {0, 1}


def test_sample_recording_exists():
    recordings = sorted((SAMPLE_DIR / "sub-88015117").rglob("*.vhdr"))
    assert len(recordings) == 2
    assert all(path.exists() for path in recordings)

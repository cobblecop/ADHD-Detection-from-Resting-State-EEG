import pytest

from adhd_classification.config import SAMPLE_DIR
from adhd_classification.predict import (
    load_model,
    load_selected_features,
    predict_frame,
)
from adhd_classification.data import load_dataset
from adhd_classification.preprocessing import read_raw_eeg


def test_model_artifact_loads():
    model = load_model()
    assert getattr(model, "n_features_in_", None) == 100
    assert set(model.classes_) == {0, 1}


def test_sample_recording_reads():
    vhdr = next(SAMPLE_DIR.rglob("*_task-restEC_eeg.vhdr"))
    raw = read_raw_eeg(vhdr)
    assert raw.info["sfreq"] == 500.0
    assert len(raw.ch_names) == 33


def test_predict_with_selected_features():
    selected = load_selected_features()
    if not selected:
        pytest.skip("models/selected_features.json has not been generated yet")

    frame = load_dataset().iloc[[0]]
    result = predict_frame(frame, selected_features=selected)
    assert list(result.columns) == ["prediction", "label", "probability_adhd"]
    assert result.iloc[0]["label"] in {"ADHD", "Healthy"}
    assert 0.0 <= result.iloc[0]["probability_adhd"] <= 1.0

"""Small Gradio demo for the saved ADHD classifier.

The demo accepts a **processed feature CSV** (one row per session) using the schema in
``data/processed/combined_features_ec_eo.csv``. Raw-EEG feature extraction is not bundled with
the artifact yet, so this is a model-inspection/demo tool rather than a clinical interface.

Run:
    python app.py
"""

from __future__ import annotations

import gradio as gr
import pandas as pd

from adhd_classification.config import DEFAULT_SELECTED_FEATURES
from adhd_classification.predict import (
    load_model,
    load_selected_features,
    predict_frame,
)

MODEL = None


def _model():
    global MODEL
    if MODEL is None:
        MODEL = load_model()
    return MODEL


def _missing_selection_message() -> str:
    return (
        "The bundled model expects 100 RFECV-selected features, but "
        f"`{DEFAULT_SELECTED_FEATURES}` is missing. Add the selected column list or retrain "
        "and save a full Pipeline. See `docs/RESULTS.md` for details."
    )


def classify(file) -> tuple[str, pd.DataFrame | None]:
    if file is None:
        return "Upload a processed feature CSV first.", None

    try:
        frame = pd.read_csv(file.name)
    except Exception as exc:
        return f"Could not read CSV: {exc}", None

    selected = load_selected_features()
    if selected is None:
        return _missing_selection_message(), None

    try:
        predictions = predict_frame(frame, model=_model(), selected_features=selected)
    except Exception as exc:
        return f"Prediction failed: {exc}", None

    positive = int(predictions["prediction"].sum())
    summary = (
        f"Scored {len(predictions)} row(s): {positive} ADHD, "
        f"{len(predictions) - positive} healthy."
    )
    return summary, predictions


with gr.Blocks(title="ADHD EEG classifier demo") as demo:
    gr.Markdown(
        "# ADHD EEG classifier\n"
        "Upload a **processed feature CSV** with the same columns as "
        "`data/processed/combined_features_ec_eo.csv` (the `ADHD` label is optional)."
    )
    with gr.Row():
        file_input = gr.File(
            label="Feature CSV",
            file_types=[".csv"],
        )
        run_button = gr.Button("Classify", variant="primary")
    summary_output = gr.Textbox(label="Summary", interactive=False)
    table_output = gr.Dataframe(label="Predictions", interactive=False)

    run_button.click(
        classify,
        inputs=file_input,
        outputs=[summary_output, table_output],
    )


if __name__ == "__main__":
    demo.launch()

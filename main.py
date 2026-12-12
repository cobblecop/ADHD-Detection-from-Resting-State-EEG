"""Backward-compatible entrypoint.

The demo now lives in :mod:`app`. Run ``python app.py`` or ``python main.py``
to launch the same Gradio interface.
"""

from app import demo

if __name__ == "__main__":
    demo.launch()

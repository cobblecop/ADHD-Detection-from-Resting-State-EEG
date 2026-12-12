"""Run the saved classifier on a processed feature CSV.

Usage:
    python scripts/predict.py data/processed/combined_features_ec_eo.csv \
        --output results/predictions.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

from adhd_classification.config import DEFAULT_MODEL, DEFAULT_SELECTED_FEATURES
from adhd_classification.predict import predict_csv


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="CSV with one or more feature rows")
    parser.add_argument("-o", "--output", type=Path, default=Path("results/predictions.csv"))
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--selected-features", type=Path, default=DEFAULT_SELECTED_FEATURES)
    args = parser.parse_args()

    selected = None
    if args.selected_features.exists():
        import json

        selected = json.loads(args.selected_features.read_text())

    predictions = predict_csv(args.input, selected_features=selected)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)
    print(f"Wrote {len(predictions)} predictions to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

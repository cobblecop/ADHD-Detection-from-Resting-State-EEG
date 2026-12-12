"""Command-line wrapper for EEG preprocessing.

Usage:
    python scripts/preprocess.py data/sample -o data/interim/preprocessed
"""

from adhd_classification.preprocessing import main

if __name__ == "__main__":
    raise SystemExit(main())

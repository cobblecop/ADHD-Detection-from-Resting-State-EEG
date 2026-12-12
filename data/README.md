# Data

## Layout

```text
data/
├── processed/   # feature tables used by the notebooks (committed)
├── sample/      # one de-identified BrainVision recording (committed)
└── interim/     # generated preprocessed files (git-ignored)
```

## Processed tables

See [`docs/DATASET.md`](../docs/DATASET.md) for the column dictionary.

| File | Rows | Class | Session |
|---|---:|---|---|
| `processed/adhd_features_ec.csv` | 75 | ADHD | Eyes closed |
| `processed/adhd_features_eo.csv` | 75 | ADHD | Eyes open |
| `processed/healthy_features_ec.csv` | 47 | Healthy | Eyes closed |
| `processed/healthy_features_eo.csv` | 47 | Healthy | Eyes open |
| `processed/combined_features_ec_eo.csv` | 244 | Both | Both |

## Sample recording

`sample/sub-88015117/` is a de-identified BrainVision recording provided as a format example and
for smoke-testing the preprocessing code. It is **not** a representative sample of the full cohort.

## Privacy

The full raw EEG dataset is not included. Do not commit identifiable EEG, clinical labels, subject
demographics or consent documents to a public repository. Use the ethics/consent terms that apply
to your data.

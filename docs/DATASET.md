# Dataset

## Cohort

The processed feature tables describe **122 subjects**:

| Class | Subjects | Sessions |
|---|---:|---:|
| ADHD | 75 | 150 (EC + EO) |
| Healthy control | 47 | 94 (EC + EO) |
| **Total** | **122** | **244** |

Each subject contributes one **eyes-closed (EC)** and one **eyes-open (EO)** resting-state
recording. `ECEO` is stored as `0` for EC and `1` for EO in the processed tables.

## Recording parameters

| Item | Value |
|---|---|
| Modality | Scalp EEG, BrainVision (`.vhdr`/`.eeg`/`.vmrk`) |
| Sampling rate | 500 Hz |
| Duration | ~120 s per session |
| Line noise | 50 Hz |
| EEG channels | 26 |
| Original channel count | 33 (26 EEG + 4 EOG + 1 ECG + 1 EMG + 1 reference) |

The sample subject is stored at:

```text
data/sample/sub-88015117/ses-1/eeg/
├── sub-88015117_ses-1_task-restEC_channels.tsv
├── sub-88015117_ses-1_task-restEC_eeg.eeg
├── sub-88015117_ses-1_task-restEC_eeg.json
├── sub-88015117_ses-1_task-restEC_eeg.vhdr
├── sub-88015117_ses-1_task-restEC_eeg.vmrk
├── sub-88015117_ses-1_task-restEO_channels.tsv
├── sub-88015117_ses-1_task-restEO_eeg.eeg
├── sub-88015117_ses-1_task-restEO_eeg.json
├── sub-88015117_ses-1_task-restEO_eeg.vhdr
└── sub-88015117_ses-1_task-restEO_eeg.vmrk
```

## Processed tables

| File | Rows | Description |
|---|---:|---|
| `adhd_features_ec.csv` | 75 | ADHD subjects, eyes closed |
| `adhd_features_eo.csv` | 75 | ADHD subjects, eyes open |
| `healthy_features_ec.csv` | 47 | Healthy controls, eyes closed |
| `healthy_features_eo.csv` | 47 | Healthy controls, eyes open |
| `combined_features_ec_eo.csv` | 244 | All sessions, modelling table |

Every row has **366 columns**:

- `26 channels × 14 features = 364` feature columns
- `ECEO` — session flag (`0` = eyes closed, `1` = eyes open)
- `ADHD` — target (`1` = ADHD, `0` = healthy control)

There are no missing values or duplicate rows in the combined table.

## Channels

```text
Fp1  Fp2  F7   F3   Fz   F4   F8
FC3  FCz  FC4  T7   C3   Cz   C4
T8   CP3  CPz  CP4  P7   P3   Pz
P4   P8   O1   Oz   O2
```

## Feature definitions

Each channel produces the following 14 columns, prefixed by the channel name
(for example `Fp1_mean`, `Fp1_theta_power`, `Fp1_hjorth_mobility`):

| Suffix | Family | Description |
|---|---|---|
| `mean` | Amplitude | Arithmetic mean of the channel |
| `skew` | Distribution | Third standardised moment |
| `kurtosis` | Distribution | Fourth standardised moment |
| `katz_fd` | Fractal | Katz fractal dimension |
| `delta_power` | Spectral | Power in 0.5–4 Hz |
| `theta_power` | Spectral | Power in 4–8 Hz |
| `alpha_power` | Spectral | Power in 8–13 Hz |
| `beta_power` | Spectral | Power in 13–30 Hz |
| `TBR` | Spectral ratio | Theta / beta ratio |
| `hurst` | Complexity | Hurst exponent |
| `hjorth_mobility` | Complexity | Hjorth mobility |
| `approx_entropy` | Complexity | Approximate entropy |
| `wavelet_energy_L1` | Time-frequency | Wavelet energy at decomposition level 1 |
| `wavelet_energy_L3` | Time-frequency | Wavelet energy at decomposition level 3 |

### Important provenance note

The repository contains the **processed feature tables** and the preprocessing notebook, but the
original feature-extraction notebook was committed as an empty file. The exact implementation of
the 14 functions above is therefore not preserved in this repository. The table above documents the
schema; if you re-extract from raw EEG, validate your implementation against the included tables
before retraining.

## Rebuilding the processed tables

The preprocessing notebook shows the cleaning steps used before feature extraction:

1. Read the BrainVision file with MNE.
2. Crop to the last 50 s.
3. Band-pass filter 0.5–100 Hz and notch filter 50 Hz.
4. Set an average EEG reference.
5. Assign EOG/ECG/EMG channel types.
6. Fit a 25-component FastICA model and remove detected ECG, EOG and muscle components.
7. Export the cleaned recording.

Feature extraction then computes the 14 features per EEG channel on the cleaned data.

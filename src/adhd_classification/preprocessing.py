"""EEG preprocessing utilities built on MNE-Python."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import mne

# Channels that should be treated as non-EEG during montage/ICA handling.
CHANNEL_TYPES: dict[str, str] = {
    "VPVA": "eog",
    "VNVB": "eog",
    "HPHL": "eog",
    "HNHR": "eog",
    "Erbs": "ecg",
    "OrbOcc": "eog",
    "Mass": "emg",
}


def read_raw_eeg(path: str | Path) -> mne.io.BaseRaw:
    """Read a BrainVision (``.vhdr``) or EDF (``.edf``) recording."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".vhdr":
        return mne.io.read_raw_brainvision(path, preload=True, verbose="ERROR")
    if suffix == ".edf":
        return mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    raise ValueError(f"Unsupported EEG file type: {path.suffix!r} (expected .vhdr or .edf)")


def preprocess_raw(
    raw: mne.io.BaseRaw,
    *,
    crop_seconds: float = 50.0,
    l_freq: float = 0.5,
    h_freq: float = 100.0,
    notch_freq: float | None = 50.0,
    ica_components: int = 25,
    random_state: int = 42,
    montage: str = "standard_1020",
) -> mne.io.BaseRaw:
    """Filter, re-reference and ICA-clean a raw EEG recording.

    Parameters
    ----------
    raw
        A preloaded MNE raw object.
    crop_seconds
        Keep only the last ``crop_seconds`` of the recording.
    l_freq, h_freq
        Band-pass edges in Hz.
    notch_freq
        Line-noise frequency to notch out, or ``None`` to skip.
    ica_components
        Number of ICA components to fit. Capped at ``n_channels - 1``.
    """
    raw = raw.copy().load_data(verbose="ERROR")

    if crop_seconds and crop_seconds > 0 and raw.times[-1] > crop_seconds:
        raw.crop(tmin=raw.times[-1] - crop_seconds, tmax=raw.times[-1])

    raw.filter(l_freq, h_freq, fir_design="firwin", verbose="ERROR")
    if notch_freq:
        raw.notch_filter(notch_freq, fir_design="firwin", verbose="ERROR")

    # Average reference works for the 26 scalp channels in this dataset.
    raw.set_eeg_reference("average", projection=False, verbose="ERROR")

    present_types = {
        name: kind for name, kind in CHANNEL_TYPES.items() if name in raw.ch_names
    }
    if present_types:
        raw.set_channel_types(present_types, verbose="ERROR")

    raw.set_montage(montage, on_missing="ignore", verbose="ERROR")

    n_components = min(ica_components, max(1, len(raw.ch_names) - 1))
    ica = mne.preprocessing.ICA(
        n_components=n_components,
        method="fastica",
        max_iter=500,
        random_state=random_state,
        verbose="ERROR",
    )
    ica.fit(raw, verbose="ERROR")

    bad_components: set[int] = set()
    for finder in ("find_bads_ecg", "find_bads_eog", "find_bads_muscle"):
        method = getattr(ica, finder, None)
        if method is None:
            continue
        try:
            indices, _ = method(raw, verbose="ERROR")
        except Exception:
            # A missing EOG/ECG channel should not abort preprocessing.
            continue
        bad_components.update(indices)

    ica.exclude = sorted(bad_components)
    return ica.apply(raw, verbose="ERROR")


def preprocess_file(
    path: str | Path,
    output_dir: str | Path | None = None,
    *,
    overwrite: bool = True,
    **kwargs,
) -> mne.io.BaseRaw:
    """Preprocess a single EEG file and optionally export it as BrainVision."""
    path = Path(path)
    cleaned = preprocess_raw(read_raw_eeg(path), **kwargs)
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = path.stem.replace("_eeg", "")
        cleaned.export(
            str(output_dir / f"{stem}_preprocessed.vhdr"),
            fmt="brainvision",
            overwrite=overwrite,
            verbose="ERROR",
        )
    return cleaned


def find_recordings(data_folder: str | Path) -> list[Path]:
    """Return all BrainVision recordings under ``data_folder``."""
    return sorted(Path(data_folder).rglob("*.vhdr"))


def process_all_patients(
    data_folder: str | Path,
    output_folder: str | Path,
    *,
    overwrite: bool = True,
    **kwargs,
) -> list[Path]:
    """Preprocess every BrainVision recording in a folder tree."""
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    for path in find_recordings(data_folder):
        cleaned = preprocess_raw(read_raw_eeg(path), **kwargs)
        stem = path.stem.replace("_eeg", "")
        destination = output_folder / f"{stem}_preprocessed.vhdr"
        cleaned.export(
            str(destination),
            fmt="brainvision",
            overwrite=overwrite,
            verbose="ERROR",
        )
        outputs.append(destination)
        print(f"Preprocessed {path} -> {destination}")

    return outputs


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="A .vhdr/.edf file or a folder to scan")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("data/interim/preprocessed"),
        help="Output folder for cleaned BrainVision files",
    )
    parser.add_argument("--crop-seconds", type=float, default=50.0)
    parser.add_argument("--notch", type=float, default=50.0)
    parser.add_argument("--ica-components", type=int, default=25)
    parser.add_argument("--no-overwrite", action="store_true")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    kwargs = dict(
        crop_seconds=args.crop_seconds,
        notch_freq=args.notch,
        ica_components=args.ica_components,
    )
    if args.input.is_dir():
        process_all_patients(
            args.input, args.output, overwrite=not args.no_overwrite, **kwargs
        )
    else:
        preprocess_file(
            args.input, args.output, overwrite=not args.no_overwrite, **kwargs
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

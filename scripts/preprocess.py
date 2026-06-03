"""
Convert raw Helsinki neonatal EEG recordings into the CSV files consumed
by the notebook.

Outputs depend on whether the patient is in the training group or the test group:

Training patients (default: 4, 5, 7, 9, 13, 14, 34, 36, 38, 39, 44, 47, 51)
    ProcessedEEG/eeg{N}_Processed.csv
        8 bipolar channels (F4-C4, C4-O2, F3-C3, C3-O1, T4-C4, C4-Cz, Cz-C3, C3-T3),
        resampled to 32 Hz, z-scored per channel. No index column.
    NewChannelAnnotations/eeg{N}_Combined_Exper_Annotations.csv
        Per-second binary seizure labels, broadcast across the 8 channel columns.
        Has an unnamed index column to match the format used by the notebook.

Test patient (default: 75)
    Test-EEG75_Cz-C3_Processed.csv  (at project root)
        Only the Cz-C3 channel, resampled to 32 Hz, z-scored. Has an index column.
    Test-Annotation_Cz-C3-EEG75.csv (at project root)
        Per-second binary labels for the Cz-C3 channel only. Has an index column.

Annotations are combined across the three expert reviewers using a majority vote
(>= 2 of 3 agree). The raw per-reviewer files are Zenodo CSVs shaped as
(seconds, 79 patients).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import mne
except ImportError as exc:
    raise SystemExit("This script requires `mne`. Run: pip install mne") from exc

BIPOLAR_PAIRS = [
    ("F4", "C4"),
    ("C4", "O2"),
    ("F3", "C3"),
    ("C3", "O1"),
    ("T4", "C4"),
    ("C4", "Cz"),
    ("Cz", "C3"),
    ("C3", "T3"),
]
TARGET_FS = 32
DEFAULT_TRAIN_PATIENTS = [4, 5, 7, 9, 13, 14, 34, 36, 38, 39, 44, 47, 51]
DEFAULT_TEST_PATIENT = 75
TEST_CHANNEL = "Cz-C3"


def normalise_channel_name(name: str) -> str:
    """Strip common EDF prefixes/suffixes so 'EEG F4-Ref' becomes 'F4'."""
    return name.upper().replace("EEG ", "").replace("-REF", "").strip()


def build_bipolar_matrix(raw: "mne.io.BaseRaw") -> np.ndarray:
    data = raw.get_data() * 1e6  # to microvolts
    name_to_idx: dict[str, int] = {}
    for idx, ch in enumerate(raw.ch_names):
        key = normalise_channel_name(ch)
        name_to_idx.setdefault(key, idx)

    pairs = []
    for a, b in BIPOLAR_PAIRS:
        if a.upper() not in name_to_idx or b.upper() not in name_to_idx:
            raise KeyError(
                f"Cannot find channel {a} or {b} in EDF. Available: {sorted(name_to_idx)}"
            )
        pairs.append(data[name_to_idx[a.upper()]] - data[name_to_idx[b.upper()]])
    return np.asarray(pairs)


def process_eeg(edf_path: Path, target_fs: int = TARGET_FS) -> pd.DataFrame:
    """Return 8-channel z-scored DataFrame resampled to target_fs."""
    raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose="ERROR")
    bipolar = build_bipolar_matrix(raw)

    src_fs = float(raw.info["sfreq"])
    if abs(src_fs - target_fs) > 0.1:
        factor = int(round(src_fs / target_fs))
        if factor < 1:
            raise ValueError(f"Source rate {src_fs} < target {target_fs}.")
        bipolar = bipolar[:, ::factor]

    mean = bipolar.mean(axis=1, keepdims=True)
    std = bipolar.std(axis=1, keepdims=True)
    bipolar = (bipolar - mean) / (std + 1e-8)

    columns = [f"{a}-{b}" for a, b in BIPOLAR_PAIRS]
    return pd.DataFrame(bipolar.T, columns=columns)


def load_reviewer_annotations(raw_dir: Path) -> dict[str, pd.DataFrame]:
    """Load the 3 reviewer CSVs into DataFrames shaped (seconds, 79 patients)."""
    out: dict[str, pd.DataFrame] = {}
    for letter in ("A", "B", "C"):
        path = raw_dir / f"annotations_2017_{letter}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run scripts/download_data.py first."
            )
        out[letter] = pd.read_csv(path)
    return out


def combine_majority(
    reviewers: dict[str, pd.DataFrame], patient_id: int
) -> np.ndarray:
    """Return per-second majority-vote labels (>= 2 of 3 reviewers agree)."""
    col = str(patient_id)
    columns = []
    for letter, df in reviewers.items():
        if col not in df.columns:
            raise KeyError(
                f"Patient {patient_id} (column {col!r}) not found in reviewer {letter} CSV."
            )
        columns.append(df[col].fillna(0).astype(int).to_numpy())
    min_len = min(len(c) for c in columns)
    stacked = np.vstack([c[:min_len] for c in columns])
    return (stacked.sum(axis=0) >= 2).astype(float)


def write_training_outputs(
    pid: int,
    df_eeg: pd.DataFrame,
    labels: np.ndarray,
    out_eeg: Path,
    out_ann: Path,
) -> None:
    df_eeg.to_csv(out_eeg / f"eeg{pid}_Processed.csv", index=False)

    n_seconds = min(len(df_eeg) // TARGET_FS, len(labels))
    labels = labels[:n_seconds]
    df_ann = pd.DataFrame({col: labels for col in df_eeg.columns})
    df_ann.to_csv(out_ann / f"eeg{pid}_Combined_Exper_Annotations.csv", index=True)


def write_test_outputs(
    pid: int,
    df_eeg: pd.DataFrame,
    labels: np.ndarray,
    project_root: Path,
) -> None:
    if TEST_CHANNEL not in df_eeg.columns:
        raise KeyError(f"Test channel {TEST_CHANNEL!r} missing from processed EEG.")

    df_eeg[[TEST_CHANNEL]].to_csv(
        project_root / f"Test-EEG{pid}_{TEST_CHANNEL}_Processed.csv",
        index=True,
    )

    n_seconds = min(len(df_eeg) // TARGET_FS, len(labels))
    labels = labels[:n_seconds]
    pd.DataFrame({TEST_CHANNEL: labels}).to_csv(
        project_root / f"Test-Annotation_{TEST_CHANNEL}-EEG{pid}.csv",
        index=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Folder containing eeg{N}.edf and annotations_2017_{A,B,C}.csv.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path("."),
        help="Where to put ProcessedEEG/, NewChannelAnnotations/, and Test-*.csv files.",
    )
    parser.add_argument(
        "--train-patients",
        type=int,
        nargs="+",
        default=DEFAULT_TRAIN_PATIENTS,
        help=f"Training patient IDs (default: {DEFAULT_TRAIN_PATIENTS}).",
    )
    parser.add_argument(
        "--test-patient",
        type=int,
        default=DEFAULT_TEST_PATIENT,
        help=f"Test patient ID (default: {DEFAULT_TEST_PATIENT}).",
    )
    args = parser.parse_args()

    out_eeg = args.project_root / "ProcessedEEG"
    out_ann = args.project_root / "NewChannelAnnotations"
    out_eeg.mkdir(parents=True, exist_ok=True)
    out_ann.mkdir(parents=True, exist_ok=True)

    print("Loading reviewer annotations...")
    reviewers = load_reviewer_annotations(args.raw_dir)

    for pid in args.train_patients:
        edf = args.raw_dir / f"eeg{pid}.edf"
        if not edf.exists():
            print(f"  [skip] {edf.name} not found")
            continue
        print(f"Training | eeg{pid}: processing EEG...")
        df_eeg = process_eeg(edf)
        labels = combine_majority(reviewers, pid)
        write_training_outputs(pid, df_eeg, labels, out_eeg, out_ann)

    test_pid = args.test_patient
    edf = args.raw_dir / f"eeg{test_pid}.edf"
    if edf.exists():
        print(f"Test     | eeg{test_pid}: processing EEG (Cz-C3 only output)...")
        df_eeg = process_eeg(edf)
        labels = combine_majority(reviewers, test_pid)
        write_test_outputs(test_pid, df_eeg, labels, args.project_root)
    else:
        print(f"  [skip] test patient eeg{test_pid}.edf not found")

    print("Done.")


if __name__ == "__main__":
    main()

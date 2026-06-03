"""
Download the Helsinki Neonatal EEG Seizure Detection Dataset from Zenodo.

Reference:
    Stevenson, N. J., Tapani, K., Lauronen, L., & Vanhatalo, S. (2019).
    A dataset of neonatal EEG recordings with seizure annotations.
    Scientific Data, 6, 190039. https://doi.org/10.1038/sdata.2019.39
    Zenodo record: https://doi.org/10.5281/zenodo.2547147
    License: CC BY 4.0

By default, only the patients used in this project are downloaded
(13 training recordings + EEG75 as the held-out test recording).
Use --patients to override.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import requests
from tqdm import tqdm

ZENODO_RECORD = "2547147"
BASE_URL = f"https://zenodo.org/records/{ZENODO_RECORD}/files"

PROJECT_TRAIN_PATIENTS = [4, 5, 7, 9, 13, 14, 34, 36, 38, 39, 44, 47, 51]
PROJECT_TEST_PATIENT = 75
DEFAULT_PATIENTS = PROJECT_TRAIN_PATIENTS + [PROJECT_TEST_PATIENT]

ANNOTATION_FILES = [
    "annotations_2017_A.csv",
    "annotations_2017_B.csv",
    "annotations_2017_C.csv",
]

CHUNK = 1024 * 256


def download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [exists] {dest.name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        with dest.open("wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as bar:
            for chunk in r.iter_content(chunk_size=CHUNK):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--patients",
        type=int,
        nargs="+",
        default=DEFAULT_PATIENTS,
        help=f"Patient IDs to download (default: {DEFAULT_PATIENTS}).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/raw"),
        help="Output directory for raw .edf and annotation .mat files.",
    )
    args = parser.parse_args()

    print(f"Output directory: {args.out.resolve()}")
    print(f"Patients to fetch: {args.patients}")
    print()

    for pid in args.patients:
        download(f"{BASE_URL}/eeg{pid}.edf", args.out / f"eeg{pid}.edf")

    for ann in ANNOTATION_FILES:
        download(f"{BASE_URL}/{ann}", args.out / ann)

    print()
    print("All downloads finished.")
    print(f"Next step: python scripts/preprocess.py --raw-dir {args.out}")


if __name__ == "__main__":
    main()

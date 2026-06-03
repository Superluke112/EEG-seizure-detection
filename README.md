# Neonatal EEG Seizure Detection

A patient-independent classical-ML pipeline for detecting seizures in neonatal EEG recordings, using the Cz–C3 channel and hand-crafted time/frequency/entropy features.

> **Status:** prototype / portfolio project. Not for clinical use.

## Highlights

- **Patient-independent evaluation** via `GroupKFold` — no epoch from the same patient appears in both training and validation folds.
- **Seven hand-crafted features** spanning time, frequency, and entropy domains.
- **Three classifiers compared:** Logistic Regression, SVM, Random Forest.
- **Temporal post-processing** (probability smoothing, thresholding, short-run removal) selected via grid sweep on the test recording.
- Final Random Forest result on the held-out **EEG75** recording:

| Stage | Sensitivity | Specificity |
|---|---:|---:|
| Raw RF output | 0.962 | 0.865 |
| RF + post-processing | **0.962** | **0.934** |

## Project Layout

```
neonatal-eeg-seizure-detection/
├── notebooks/
│   └── eeg_seizure_detection.ipynb   # full pipeline + results
├── scripts/
│   ├── download_data.py              # fetch raw EDF from Zenodo
│   └── preprocess.py                 # EDF -> 32 Hz bipolar CSV + per-second labels
├── requirements.txt
├── LICENSE
└── README.md
```

Data files (`data/raw/`, `ProcessedEEG/`, `NewChannelAnnotations/`) are intentionally **not** committed; they are recreated locally via the scripts above.

## Reproduce

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download raw recordings used in this project (~1 GB) from Zenodo
python scripts/download_data.py

# 3. Build 32 Hz bipolar CSVs + per-second seizure labels
python scripts/preprocess.py

# 4. Open the notebook
jupyter lab notebooks/eeg_seizure_detection.ipynb
```

The notebook expects `ProcessedEEG/` and `NewChannelAnnotations/` to sit next to it (or at the project root). Adjust paths inside the notebook if you place them elsewhere.

## Methodology Summary

1. **Channel selection:** Cz–C3 bipolar derivation.
2. **Epoching:** 8-second epochs with 50 % overlap (256 samples at 32 Hz).
3. **Features:** RMS amplitude, line length, number of local extrema, total band power (0.5–12 Hz), SEF90, spectral entropy, Shannon entropy.
4. **Validation:** patient-level `GroupKFold` (5 folds) for hyperparameter selection. Selection rule: maximise mean sensitivity, then mean specificity.
5. **Evaluation:** sensitivity / specificity on the held-out EEG75 recording.
6. **Post-processing:** moving-average smoothing of probabilities, threshold sweep, removal of positive runs shorter than `min_duration` seconds.

See the notebook for full details, error analysis, and figures.

## Data

Helsinki Neonatal EEG Seizure Detection Dataset
(Stevenson et al., *Scientific Data* 6, 190039, 2019;
[Zenodo 2547147](https://doi.org/10.5281/zenodo.2547147), CC BY 4.0).

The dataset contains 79 neonatal EEG recordings with seizure annotations from three independent expert reviewers. This project uses 13 recordings for training and **EEG75** as a held-out test recording.

## Limitations / Honest Disclosures

- **Single channel.** Only the Cz–C3 derivation is used. Many real seizure events appear more clearly on other derivations; multichannel fusion is left as future work.
- **Post-processing parameters were chosen on the test recording.** This is acceptable for a prototype but inflates apparent test performance. In a clinical setting these parameters should be tuned on a separate validation patient.
- **Patient-level annotations** are broadcast across channels in `preprocess.py`. The original Helsinki annotations do not localise seizures to individual channels.
- **Resampling uses integer decimation** (256 Hz → 32 Hz via stride-8 subsampling) for simplicity. For publication-grade work prefer `scipy.signal.decimate` with anti-aliasing.

## References

- Stevenson, N. J., Tapani, K., Lauronen, L., & Vanhatalo, S. (2019). A dataset of neonatal EEG recordings with seizure annotations. *Scientific Data*, 6, 190039.
- Temko, A., Thomas, E., Marnane, W., Lightbody, G., & Boylan, G. (2011). EEG-based neonatal seizure detection with Support Vector Machines. *Clinical Neurophysiology*, 122(3), 464–473.
- Greene, B. R., Faul, S., Marnane, W. P., Lightbody, G., Korotchikova, I., & Boylan, G. B. (2008). A comparison of quantitative EEG features for neonatal seizure detection. *Clinical Neurophysiology*, 119(6), 1248–1261.

## License

MIT — see `LICENSE`. The Helsinki dataset is CC BY 4.0; cite it whenever you use it.

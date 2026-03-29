# CEG3004 DSP Mini-Project: Environmental Sound Classification

**Group: Pr_24**

## Overview

A robust audio classification pipeline for Environmental Sound Classification (ESC-50 dataset) that performs well under clean, noisy, and band-limited conditions. The system extracts meaningful DSP features from 5-second audio clips and classifies them into 50 sound categories using a machine learning model.

## Project Structure

```
DSP_Project/
├── ceg3004_project_colab.py   # Main source code (Colab notebook)
├── Pr_24_model.joblib         # Trained model file
├── Pr_24_predictions.csv      # Predictions on submission set
├── README.md                  # This file
├── .gitignore                 # Git ignore rules
└── data/                      # Dataset (not included in repo)
    ├── train/
    │   ├── audio/             # 1600 training WAV files
    │   └── labels.csv         # Training labels (50 classes)
    └── submission/
        ├── audio/             # 1200 submission WAV files (clean/noisy/bandlimited)
        └── metadata.csv       # Submission metadata
```

## DSP Pipeline

### 1. Preprocessing (`preprocess_audio`)
- **Pre-emphasis filter** (coefficient = 0.97): Boosts high-frequency content to improve spectral feature resolution
- **Silence trimming** (threshold = 25 dB): Removes non-informative leading/trailing silence
- **Fixed-length normalization**: Pads or truncates all clips to exactly 5 seconds for consistent feature dimensions
- **RMS normalization**: Normalizes amplitude to unit RMS energy for volume-invariant classification

### 2. Feature Extraction (`extract_features`)
A comprehensive set of DSP features is extracted from each audio clip:

| Feature | Dimensions | Description |
|---------|-----------|-------------|
| MFCC + Delta + Delta-Delta | 120 | 20 MFCCs with 1st and 2nd order derivatives, mean + std pooling |
| Log-Mel Spectrogram (CMVN) | 80 | 40 mel bands with Cepstral Mean and Variance Normalization |
| Spectral Centroid | 5 | Center of mass of the spectrum |
| Spectral Bandwidth | 5 | Width of the spectral band |
| Spectral Rolloff | 5 | Frequency below which 85% of energy is contained |
| Spectral Flatness | 5 | Measure of noise-like vs tonal character |
| Spectral Contrast | 35 | Peak-valley difference across 7 frequency bands |
| Zero Crossing Rate | 5 | Rate of sign changes in the waveform |
| Chroma | 60 | 12-bin pitch class distribution |
| RMS Energy | 5 | Root mean square energy over time |
| Tonnetz | 30 | Tonal centroid features from harmonic component |

**Total: 355 features per clip**

**Robust pooling** is applied to all frame-level features: mean, standard deviation, median, min, and max statistics capture both central tendency and temporal variation.

**CMVN (Cepstral Mean and Variance Normalization)** is applied to the log-mel spectrogram to improve robustness against channel and noise variations.

### 3. Model (`RandomForestClassifier`)
- **Algorithm**: Random Forest with 500 decision trees
- **Class balancing**: `class_weight='balanced'` handles any class imbalance
- **Feature scaling**: StandardScaler normalizes all features before classification
- **Hyperparameters**: `min_samples_split=3`, `max_features='sqrt'`

### 4. Training-Time Augmentation
To improve robustness against noisy and band-limited test conditions, augmented training samples are generated:

- **Additive noise**: White Gaussian noise at random SNR (10-25 dB)
- **Random bandpass filter**: Butterworth filter with randomized cutoff frequencies (simulates bandwidth limitation)
- **Random gain**: Volume perturbation between -6 and +6 dB

2 augmented copies per training clip are generated, tripling the effective training set (1600 original + 3200 augmented = 4800 total samples).

## Robustness Design

The pipeline is specifically designed to handle three test conditions:
- **Clean**: High-quality features with robust pooling statistics
- **Noisy**: CMVN normalization + noise augmentation during training
- **Band-limited**: Pre-emphasis filter + bandpass augmentation during training

## How to Reproduce

### Option 1: Google Colab (Recommended)
1. Open [Google Colab](https://colab.research.google.com/)
2. Upload `ceg3004_project_colab.py` or open the notebook link
3. Set `GROUP_ID = "Pr_24"` in the first cell
4. Run all cells in order (1 through 10)
5. The dataset downloads automatically from Google Drive
6. Output files (`Pr_24_model.joblib` and `Pr_24_predictions.csv`) are downloaded automatically

### Option 2: Local Setup
1. Clone this repository:
   ```bash
   git clone https://github.com/<username>/CEG3004-DSP-Project.git
   cd CEG3004-DSP-Project
   ```
2. Install dependencies:
   ```bash
   pip install numpy scipy pandas scikit-learn librosa soundfile tqdm
   ```
3. Place the dataset in `data/` directory (same structure as above)
4. Set `DATA_ROOT` to your local project path in the script
5. Run the script or notebook cells in order

## Dependencies

- Python 3.8+
- numpy
- scipy
- pandas
- scikit-learn
- librosa
- soundfile
- tqdm

## Output Files

- `Pr_24_model.joblib` - Trained RandomForest model (scikit-learn Pipeline)
- `Pr_24_predictions.csv` - Predictions with columns: `clip_id`, `predicted_label` (1200 rows)

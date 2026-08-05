# Barbell Exercise Classification & Repetition Counting

A machine learning pipeline that classifies barbell exercises (bench press, squat, deadlift, overhead press, row) and counts repetitions from raw wrist-worn accelerometer and gyroscope data — built end-to-end from a wearable sensor dataset, achieving **99.8% test accuracy** with a Random Forest classifier.

![Squat accelerometer/gyroscope signal](reports/figures/Squat%20(A).png)

## Overview

This project explores whether a single wrist-worn IMU (accelerometer + gyroscope) can reliably:
1. **Classify** which barbell exercise is being performed
2. **Count repetitions** automatically within a set

It's built on top of the [Cookiecutter Data Science](https://drivendata.github.io/cookiecutter-data-science/) template and follows a full data science workflow: raw sensor ingestion → cleaning → feature engineering → feature selection → model comparison → evaluation.

## Dataset

- **Source:** Raw MetaMotion accelerometer (12.5 Hz) and gyroscope (25 Hz) CSV exports
- **5 participants** performing 5 exercises: bench press, squat, deadlift, overhead press (OHP), and barbell row, plus resting (sitting/standing) baseline recordings
- **2 intensity categories** per set: heavy (~5 reps) and medium (~10 reps)
- Data collected via a wrist-mounted MetaWear sensor, timestamped and resampled to a common 200ms frequency

## Pipeline

### 1. Data ingestion — `src/data/make_dataset.py`
Reads all raw accelerometer/gyroscope CSVs, extracts participant/exercise/category labels from filenames, merges the two sensor streams on a shared timestamp index, and resamples to 200ms intervals.

### 2. Outlier removal — `src/features/remove_outliers.py`
Compares three outlier detection methods on each sensor axis:
- **IQR** (distribution-based)
- **Chauvenet's criterion** (distribution-based, assumes normality) — chosen as the final method
- **Local Outlier Factor** (distance-based)

Outliers are removed per exercise label (so a "heavy squat" spike isn't flagged against a "resting" baseline) and replaced via interpolation.

### 3. Feature engineering — `src/features/build_features.py`
- Missing value interpolation
- **Butterworth lowpass filter** to smooth sensor noise
- **PCA** for dimensionality reduction
- **Sum-of-squares magnitude** features (`acc_r`, `gyr_r`) — orientation-independent signal strength
- **Temporal abstraction** — rolling mean/std over a sliding window
- **Frequency-domain features** via Fourier transformation (dominant frequency, power spectral entropy)
- **K-means clustering** on accelerometer axes (optimal *k* chosen via elbow method)

### 4. Repetition counting — `src/features/count_repetitions.py`
Applies a lowpass filter to the acceleration magnitude signal and counts local maxima (peaks) as repetitions, with exercise-specific cutoff frequencies tuned per movement pattern (e.g. rows use gyroscope data instead of accelerometer, since the dominant motion differs). Evaluated against ground-truth rep counts using mean absolute error.

### 5. Feature selection & model training — `src/models/train_model.py`
- **Forward feature selection** using a decision tree to rank the 10 most predictive features
- Compared 5 feature-set variants (basic sensor readings → basic + PCA/squared → + temporal → + frequency/cluster → forward-selected top 10) across **5 classifiers**: Neural Network, Random Forest, KNN, Decision Tree, and Naive Bayes
- Also validated with a **participant-based train/test split** (holding out one participant entirely) to check generalization beyond the people in the training data, not just unseen sets

## Results

**Best model: Random Forest with forward-selected features — 99.8% test accuracy**

| Model | Notes |
|---|---|
| **Random Forest** | Best performer, grid-searched hyperparameters |
| Neural Network | Competitive, averaged over multiple runs due to random initialization |
| KNN | Grid-searched |
| Decision Tree | Grid-searched |
| Naive Bayes | Baseline comparison |

Confusion matrices were generated for both the standard train/test split and the participant-holdout split to sanity-check that performance wasn't just an artifact of seeing similar sets from the same person.

## Tech Stack

- **Python 3.8**
- **pandas / numpy** — data manipulation
- **scikit-learn** — classification models, PCA, clustering, LOF, grid search
- **scipy** — signal processing (Butterworth filter, Chauvenet's criterion, peak detection)
- **matplotlib / seaborn** — visualization

## Project Structure

```
├── data
│   ├── raw/MetaMotion/          # raw sensor CSVs
│   └── interim/                 # pickled intermediate datasets at each pipeline stage
├── reports/figures/             # exercise signal visualizations
├── src
│   ├── data/make_dataset.py             # raw CSV ingestion + resampling
│   ├── features/
│   │   ├── remove_outliers.py           # IQR / Chauvenet / LOF outlier detection
│   │   ├── build_features.py            # filtering, PCA, temporal & frequency features, clustering
│   │   ├── count_repetitions.py         # peak-detection based rep counter
│   │   ├── DataTransformation.py        # lowpass filter + PCA helper classes
│   │   ├── TemporalAbstraction.py       # rolling window feature helper
│   │   └── FrequencyAbstraction.py      # Fourier transform feature helper
│   ├── models/
│   │   ├── LearningAlgorithms.py        # classifier wrappers + forward selection
│   │   └── train_model.py               # feature selection, model comparison, evaluation
│   └── visualization/visualize.py       # exploratory signal plots
└── requirements.txt
```

## Running the Project

```bash
git clone https://github.com/yourusername/barbell-exercise-classification.git
cd barbell-exercise-classification

conda create -n barbell-exercises python=3.8
conda activate barbell-exercises
pip install -r requirements.txt
```

Run the pipeline in order (each script reads the previous stage's pickled output):

```bash
python src/data/make_dataset.py
python src/features/remove_outliers.py
python src/features/build_features.py
python src/features/count_repetitions.py
python src/models/train_model.py
```

## Acknowledgements

The outlier detection, signal filtering (`LowPassFilter`, `PrincipalComponentAnalysis`), and temporal/frequency abstraction utility classes are adapted from *Mark Hoogendoorn & Burkhardt Funk, "Machine Learning for the Quantified Self" (Springer, 2017)*, with updates from Dave Ebbelaar.

## Possible Improvements

- `predict_model.py` — currently a stub; a saved-model inference script for classifying new, unseen sets would complete the pipeline
- Expand to more participants/exercises for broader generalization testing

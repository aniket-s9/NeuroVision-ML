<<<<<<< HEAD
<<<<<<< HEAD
# EEG Eye State — Machine Learning Production Pipeline

A modular, production-ready Python Machine Learning project that classifies whether a subject's eyes are **open (0)** or **closed (1)** from 14 continuous EEG sensor measurements (**UCI Machine Learning Repository, Dataset ID: 264**).

The project is structured entirely as **pure Python modules (`.py` files)** with a dedicated virtual environment (`venv`) and a single command-line entry point (`main.py` / `run.sh`).

---

## 1. Project Architecture

```
ML-PROJ/
│
├── venv/                      # Dedicated Python Virtual Environment
├── main.py                    # Master CLI Entry Point (runs complete ML pipeline)
├── run.sh                     # Automated runner script (activates venv & executes main.py)
├── requirements.txt           # Project dependencies
├── README.md                  # Comprehensive documentation & results
│
├── src/                       # Modular source packages
│   ├── __init__.py
│   ├── config.py              # Central configurations, paths, random seeds, electrode channels
│   ├── data_loader.py         # UCI download, data validation & 4-row artifact cleaning
│   ├── eda.py                 # Univariate, bivariate & correlation visual generation
│   ├── preprocessing.py       # Stratified & chronological splitting, feature engineering
│   ├── models.py              # Baseline, advanced, and ensemble Scikit-Learn pipelines
│   ├── evaluation.py          # Metric scoring, confusion matrices, ROC/PR curves, CV runners
│   ├── temporal_analysis.py   # Investigation of temporal autocorrelation & data leakage
│   ├── feature_selection.py   # Filter (MI/ANOVA), Model-based, and RFE selection
│   ├── unsupervised.py        # K-Means (Elbow + Silhouette), DBSCAN, Agglomerative, PCA
│   ├── tuning.py              # RandomizedSearchCV hyperparameter optimization
│   └── final_evaluation.py   # Champion model diagnostics, dashboard CSV, model serialization
│
├── results/                   # 18 exported publication-quality figures & dashboard CSV
│   ├── feature_histograms.png
│   ├── feature_boxplots.png
│   ├── target_distribution.png
│   ├── features_by_target.png
│   ├── violin_plots.png
│   ├── correlation_heatmap.png
│   ├── feature_target_correlation.png
│   ├── baseline_cv_comparison.png
│   ├── filter_feature_selection.png
│   ├── model_feature_importance.png
│   ├── kmeans_elbow_silhouette.png
│   ├── kmeans_vs_true_labels.png
│   ├── pca_explained_variance.png
│   ├── pca_2d_visualization.png
│   ├── final_model_evaluation.png
│   ├── final_dashboard.png
│   └── model_comparison_dashboard.csv
│
├── models/                    # Serialized production models
│   └── best_model.joblib      # Serialized Champion Model (HistGradientBoosting)
│
└── data/                      # Cached datasets (raw & cleaned)
    ├── eeg_raw.parquet
    └── eeg_clean.parquet
```

---

## 2. Quickstart: How to Run

### Option A: Using the Automated Runner Script (Recommended)
Simply run:
```bash
./run.sh
```
This automatically verifies the virtual environment (`venv`), installs dependencies if missing, and executes `main.py`.

### Option B: Using the Virtual Environment Directly
```bash
# 1. Activate the virtual environment
source venv/bin/activate

# 2. Run the complete end-to-end pipeline
python main.py

# Optional: Run without re-generating visual plots for fast evaluation
python main.py --skip-eda
```

---

## 3. Dataset & Data Cleaning Rationale

- **Source**: UCI Machine Learning Repository (ID: 264)
- **Raw Dimensions**: 14,980 rows × 14 continuous EEG electrode channels (`AF3`, `F7`, `F3`, `FC5`, `T7`, `P7`, `O1`, `O2`, `P8`, `T8`, `FC6`, `F4`, `F8`, `AF4`) + 1 binary target (`eyeDetection`).
- **Missing Values**: 0 across all channels.
- **Hardware Telemetry Artifact Cleaning**:
  - The official documentation claims the dataset is clean. However, exhaustive quality auditing identified **4 corrupted rows** (indices `898`, `10386`, `11509`, `13179`) with impossible voltage spikes up to **715,897 µV** (normal human scalp voltages are 10–100 µV with ~4,000–4,500 µV headset baseline).
  - These 4 corrupted instances (0.026% of data) represent hardware disconnects/telemetry loss and were removed with physiological justification, leaving **14,976 high-quality continuous samples** (8,254 Open, 6,722 Closed).

---

## 4. Master Experimental Results

All models were evaluated using Scikit-Learn Pipelines to prevent data leakage.

### 4.1 Test Set Performance Comparison (Random 80/20 Stratified Split)

| Model | Category | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|---|
| **KNN (k=5)** | Baseline | **96.46%** | 96.68% | 95.39% | **0.9603** | 0.9918 |
| **Stacking (LR+RF+ET)** | Ensemble | 94.99% | 94.82% | 93.98% | **0.9440** | 0.9904 |
| **Extra Trees** | Advanced | 94.93% | 96.20% | 92.34% | **0.9423** | 0.9912 |
| **HGB (Tuned)** | Tuned | **94.26%** | **94.06%** | **93.09%** | **0.9357** | **0.9890** |
| **Hard Voting** | Ensemble | 94.09% | 94.99% | 91.67% | **0.9330** | 0.9387 |
| **Soft Voting** | Ensemble | 94.03% | 94.64% | 91.90% | **0.9325** | 0.9871 |
| **Random Forest** | Advanced | 93.02% | 93.89% | 90.33% | **0.9208** | 0.9828 |
| **RF (Tuned)** | Tuned | 92.72% | 94.06% | 89.44% | **0.9169** | 0.9824 |
| **XGBoost** | Advanced | 92.62% | 92.90% | 90.48% | **0.9168** | 0.9790 |
| **GB (Tuned)** | Tuned | 92.32% | 91.82% | 91.00% | **0.9141** | 0.9790 |
| **HistGradientBoosting** | Advanced | 92.29% | 92.71% | 89.89% | **0.9128** | 0.9805 |
| **Bagging (DT)** | Ensemble | 92.16% | 92.56% | 89.74% | **0.9113** | 0.9758 |
| **Gradient Boosting** | Advanced | 91.02% | 91.38% | 88.33% | **0.8983** | 0.9689 |
| **SVM (RBF)** | Advanced | 89.85% | 91.67% | 85.13% | **0.8828** | 0.9614 |
| **Decision Tree** | Baseline | 82.84% | 80.85% | 80.97% | **0.8091** | 0.8267 |
| **AdaBoost** | Advanced | 71.23% | 73.42% | 56.28% | **0.6372** | 0.7726 |
| **Logistic Regression** | Baseline | 63.05% | 61.49% | 47.36% | **0.5351** | 0.6692 |
| **Gaussian Naive Bayes** | Baseline | 62.18% | 58.24% | 55.69% | **0.5694** | 0.6675 |

---

### 4.2 Temporal Leakage Investigation: Random vs. Chronological Holdout

To rigorously test whether high accuracy is an artifact of sequential leakage:

| Model | Random F1 | Chronological F1 | Performance Drop ($\Delta$) | Random Accuracy | Chronological Accuracy |
|---|---|---|---|---|---|
| **KNN (k=5)** | **0.9603** | **0.1877** | **-0.7726** | 96.46% | 51.17% |
| **Decision Tree** | **0.8091** | **0.1744** | **-0.6347** | 82.84% | 51.97% |
| **Logistic Regression** | **0.5351** | **0.1964** | **-0.3387** | 63.05% | 27.90% |
| **Gaussian Naive Bayes** | **0.5694** | **0.1317** | **-0.4377** | 62.18% | 27.40% |

**Key Academic Takeaway for Viva**:
In continuous EEG, temporally adjacent samples (sampled every ~7.8 ms) exhibit strong autocorrelation. Random shuffling places adjacent time-points in both train and test splits, causing severe **temporal leakage**. When trained strictly on past data and evaluated on future unseen continuous time, performance drops to ~51% (chance level).

---

### 4.3 Unsupervised Learning & PCA Findings

- **PCA**:
  - PC1 explains **43.7%** of total variance; PC2 explains **16.2%**.
  - 8 components capture 90% variance; 10 components capture 95% variance; 12 components capture 99% variance.
  - Feeding PCA projections into tree-based models resulted in lower F1 scores compared to raw electrode features, showing that tree algorithms benefit from orthogonal, axis-aligned channel voltage boundaries.
- **K-Means Clustering**:
  - $K=2$ produces a silhouette score of **0.507**.
  - Comparing clusters with eye states reveals that clustering captures dominant continuous background EEG rhythms rather than subtle ocular state transitions.

---

### 4.4 Champion Model & Serialization

- **Selected Model**: `HistGradientBoostingClassifier(learning_rate=0.2, max_iter=300, random_state=42)`
- **Artifact Path**: `models/best_model.joblib`
- **Confusion Matrix Breakdown** (Test Set $N=2,996$):
  - True Negatives (Open $\rightarrow$ Open): **1,572**
  - False Positives (Open $\rightarrow$ Closed): **79**
  - False Negatives (Closed $\rightarrow$ Open): **93**
  - True Positives (Closed $\rightarrow$ Closed): **1,252**
- **Test Metrics**: Accuracy: **94.26%** | F1: **0.9357** | ROC-AUC: **0.9890**

---

## 5. Limitations & Future Scope

1. **Single-Subject Recording**: Data represents one 117-second session for one participant; models cannot generalize to cross-subject populations without multi-subject datasets.
2. **Frequency Domain Features**: The raw dataset lacks spectral features. In future iterations, computing Power Spectral Density (PSD) in Delta (0.5–4 Hz), Theta (4–8 Hz), Alpha (8–13 Hz), and Beta (13–30 Hz) bands would enhance temporal generalization.
3. **Deep Sequence Modeling**: Recurrent architectures (LSTM, GRU, 1D-CNN) with sliding window sequences would explicitly model temporal dependencies and resolve chronological degradation.
=======
# NeuroVision-ML
An end-to-end machine learning pipeline for EEG signal analysis and eye-state classification using feature engineering, ensemble learning, hyperparameter optimization, and model evaluation.
>>>>>>> 1bd62305ffc59722c85abc7f2d534701e21f5806
=======

>>>>>>> 4d101fc5e09254343ccdadcdec77c7fe937473fc

"""
Data Loading, Quality Validation, and Artifact Cleaning Module.
"""

import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from ucimlrepo import fetch_ucirepo
from src.config import DATA_DIR, UCI_DATASET_ID, TARGET_COL, FEATURE_COLS


def load_dataset():
    """
    Load EEG Eye State dataset from local cache or directly from UCI ML Repository.
    
    Returns:
        tuple: (df_raw, df_clean)
            df_raw: Original 14,980 samples
            df_clean: 14,976 samples with 4 severe hardware glitches removed
    """
    raw_parquet = DATA_DIR / "eeg_raw.parquet"
    clean_parquet = DATA_DIR / "eeg_clean.parquet"
    raw_csv = DATA_DIR / "eeg_raw.csv"
    clean_csv = DATA_DIR / "eeg_clean.csv"

    if raw_parquet.exists() and clean_parquet.exists():
        print(f"Loading cached parquet dataset from {DATA_DIR}...")
        return pd.read_parquet(raw_parquet), pd.read_parquet(clean_parquet)

    if raw_csv.exists() and clean_csv.exists():
        print(f"Loading cached CSV dataset from {DATA_DIR}...")
        df_raw = pd.read_csv(raw_csv)
        df_clean = pd.read_csv(clean_csv)
        validate_dataset(df_raw)
        return df_raw, df_clean

    print("Fetching EEG Eye State dataset (ID: 264) from UCI ML Repository...")
    try:
        dataset = fetch_ucirepo(id=UCI_DATASET_ID)
        X_raw = dataset.data.features
        y_raw = dataset.data.targets
        df_raw = pd.concat([X_raw, y_raw], axis=1)
        print(f"Successfully loaded {len(df_raw)} records from UCI.")
    except Exception as e:
        print(f"Error fetching from UCI: {e}")
        raise

    # Perform data quality validation report
    validate_dataset(df_raw)

    # Detect and clean severe hardware artifacts
    df_clean = clean_artifacts(df_raw)

    # Save cache
    try:
        df_raw.to_parquet(raw_parquet, index=False)
        df_clean.to_parquet(clean_parquet, index=False)
        print(f"Cached processed datasets to {DATA_DIR}.")
    except Exception:
        df_raw.to_csv(raw_csv, index=False)
        df_clean.to_csv(clean_csv, index=False)
        print(f"Cached datasets as CSV in {DATA_DIR}.")

    return df_raw, df_clean


def validate_dataset(df):
    """
    Perform exhaustive data validation checks and print a structured quality report.
    """
    print("\n" + "=" * 65)
    print("                DATA QUALITY VALIDATION REPORT")
    print("=" * 65)

    # Dimensions
    print(f"Total Rows:     {df.shape[0]}")
    print(f"Total Columns:  {df.shape[1]}")

    # Missing values
    missing_count = df.isnull().sum().sum()
    print(f"Missing Values: {missing_count} (across all columns)")

    # Duplicate rows
    dup_count = df.duplicated().sum()
    dup_pct = (dup_count / len(df)) * 100
    print(f"Duplicate Rows: {dup_count} ({dup_pct:.2f}%)")

    # Constant (zero-variance) features via sklearn VarianceThreshold
    features = [c for c in df.columns if c != TARGET_COL]
    vt = VarianceThreshold(threshold=0.0).fit(df[features])
    constant_cols = [col for col, keep in zip(features, vt.get_support()) if not keep]
    print(f"Constant Features (VarianceThreshold): {constant_cols if constant_cols else 'None'}")

    # Data types
    dtypes_summary = df.dtypes.value_counts().to_dict()
    print(f"Data Types: {dtypes_summary}")

    # Target integrity & distribution
    unique_targets = sorted(df[TARGET_COL].unique())
    target_counts = df[TARGET_COL].value_counts().to_dict()
    target_pct = (df[TARGET_COL].value_counts(normalize=True) * 100).to_dict()
    print(f"Target Column: '{TARGET_COL}' | Valid classes: {unique_targets}")
    print(f"Class 0 (Eyes Open):   {target_counts.get(0, 0)} ({target_pct.get(0, 0):.1f}%)")
    print(f"Class 1 (Eyes Closed): {target_counts.get(1, 0)} ({target_pct.get(1, 0):.1f}%)")

    # Outlier / Artifact inspection
    glitch_mask = (df[features] > 10000).any(axis=1) | (df[features] < 500).any(axis=1)
    glitch_indices = df[glitch_mask].index.tolist()
    print(f"\nSevere Sensor Recording Artifacts (>10,000 or <500 µV):")
    print(f"  Found {len(glitch_indices)} corrupted rows: indices {glitch_indices}")
    for idx in glitch_indices:
        bad_channels = df.loc[idx, features][(df.loc[idx, features] > 10000) | (df.loc[idx, features] < 500)].to_dict()
        print(f"  Row {idx}: {bad_channels}")

    print("=" * 65 + "\n")


def clean_artifacts(df_raw):
    """
    Remove extreme recording spikes with physiological justification.
    Normal scalp potentials are 10-100 uV (baseline ~4,000-4,500 uV). Spikes
    reaching 715,897 uV are physical impossibilities caused by sensor disconnect.
    """
    features = [c for c in df_raw.columns if c != TARGET_COL]
    glitch_mask = (df_raw[features] > 10000).any(axis=1) | (df_raw[features] < 500).any(axis=1)
    df_clean = df_raw[~glitch_mask].reset_index(drop=True)

    print("Data Cleaning Applied:")
    print(f"  Raw sample count:     {len(df_raw)}")
    print(f"  Telemetry artifacts:  {glitch_mask.sum()} rows ({glitch_mask.sum()/len(df_raw)*100:.3f}%)")
    print(f"  Cleaned sample count: {len(df_clean)}")
    print(f"  Retained balance:     Open={df_clean[TARGET_COL].value_counts()[0]} | Closed={df_clean[TARGET_COL].value_counts()[1]}")
    return df_clean

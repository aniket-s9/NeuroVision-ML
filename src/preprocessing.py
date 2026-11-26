"""
Data Preprocessing, Splitting, and Feature Engineering Module.
"""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from src.config import RANDOM_STATE, TARGET_COL, FEATURE_COLS, ELECTRODE_GROUPS, HEMISPHERE_PAIRS


def split_data(df, test_size=0.20):
    """
    Perform stratified train/test split via scikit-learn.
    Guarantees that train and test distributions mirror the full dataset.
    """
    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )
    return X, y, X_train, X_test, y_train, y_test


def split_chronological(X, y, train_ratio=0.80):
    """
    Create a chronological split without shuffling via sklearn train_test_split(shuffle=False).
    Uses earlier observations for training and subsequent observations for testing.
    """
    test_size = round(1.0 - train_ratio, 10)
    return train_test_split(X, y, test_size=test_size, shuffle=False)


class EEGFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Scikit-learn compatible transformer for domain-specific EEG feature engineering:
    1. Anatomical regional statistics (frontal, temporal, parietal, occipital)
    2. Left-Right hemisphere asymmetries (differential signal)
    3. Cross-channel dispersion metrics (range, mean, standard deviation)
    """

    def fit(self, X, y=None):
        self.feature_names_in_ = (
            list(X.columns) if hasattr(X, "columns") else list(FEATURE_COLS)
        )
        return self

    def transform(self, X):
        df_eng = (
            X.copy()
            if isinstance(X, pd.DataFrame)
            else pd.DataFrame(X, columns=self.feature_names_in_)
        )

        for region, channels in ELECTRODE_GROUPS.items():
            available = [c for c in channels if c in df_eng.columns]
            if available:
                df_eng[f"{region}_mean"] = df_eng[available].mean(axis=1)
                df_eng[f"{region}_std"] = df_eng[available].std(axis=1)

        for left, right in HEMISPHERE_PAIRS:
            if left in df_eng.columns and right in df_eng.columns:
                df_eng[f"{left}_minus_{right}"] = df_eng[left] - df_eng[right]

        all_channels = [c for c in FEATURE_COLS if c in df_eng.columns]
        df_eng["channel_range"] = df_eng[all_channels].max(axis=1) - df_eng[all_channels].min(axis=1)
        df_eng["channel_mean"] = df_eng[all_channels].mean(axis=1)
        df_eng["channel_std"] = df_eng[all_channels].std(axis=1)

        self._output_columns = list(df_eng.columns)
        return df_eng

    def get_feature_names_out(self, input_features=None):
        return getattr(self, "_output_columns", self.feature_names_in_)


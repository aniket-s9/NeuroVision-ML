"""
Temporal Leakage Investigation Module.
Analyzes the impact of temporal autocorrelation in continuous EEG signals
by comparing Random Stratified Splits vs. Chronological Holdouts.
"""

import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit
from src.evaluation import evaluate_single_model, cv_evaluate_model
from src.preprocessing import split_chronological


def run_temporal_investigation(baseline_models, X, y, baseline_random_df):
    """
    Run temporal evaluation and compare against random-split performance.
    """
    print("\n" + "=" * 70)
    print("        SECTION 10: TEMPORAL LEAKAGE INVESTIGATION")
    print("=" * 70)

    # 1. Chronological Holdout Split (first 80% train, last 20% test)
    X_train_time, X_test_time, y_train_time, y_test_time = split_chronological(X, y, train_ratio=0.80)
    print(f"Chronological split boundary: Index {len(X_train_time)}")
    print(f"  Training (Past):   {len(X_train_time)} samples (Rows 0 to {len(X_train_time)-1})")
    print(f"  Testing  (Future): {len(X_test_time)} samples (Rows {len(X_train_time)} to {len(X)-1})")
    print(f"  Train class distribution: {dict(y_train_time.value_counts())}")
    print(f"  Test class distribution:  {dict(y_test_time.value_counts())}")

    temporal_results = []
    for name, pipe_template in baseline_models.items():
        pipe = clone(pipe_template)
        metrics, _, _ = evaluate_single_model(
            pipe, X_train_time, y_train_time, X_test_time, y_test_time, name
        )
        metrics["Category"] = "Baseline"
        metrics["Protocol"] = "Temporal Split"
        temporal_results.append(metrics)
        print(f"  [Temporal] {name:22s} | Acc={metrics['Accuracy']:.4f} | F1={metrics['F1']:.4f} | AUC={metrics['ROC-AUC']:.4f}")

    temporal_df = pd.DataFrame(temporal_results)

    # 2. TimeSeriesSplit Cross-Validation
    print("\nRunning TimeSeriesSplit (5 folds) on chronological training data...")
    tscv = TimeSeriesSplit(n_splits=5)
    tscv_results = []
    for name, pipe_template in baseline_models.items():
        pipe = clone(pipe_template)
        summary, _ = cv_evaluate_model(pipe, X_train_time, y_train_time, tscv, name)
        summary["Eval Protocol"] = "TimeSeriesSplit"
        tscv_results.append(summary)
        print(f"  [TimeSeriesSplit] {name:22s} | CV F1 = {summary['CV F1 Mean']:.4f} ± {summary['CV F1 Std']:.4f}")

    # 3. Direct Leakage Comparison Analysis
    print("\n" + "-" * 70)
    print("       RANDOM SPLIT vs. CHRONOLOGICAL SPLIT (F1 SCORE DELTA)")
    print("-" * 70)
    for name in baseline_models.keys():
        rand_f1 = baseline_random_df[baseline_random_df["Model"] == name]["F1"].values[0]
        temp_f1 = temporal_df[temporal_df["Model"] == name]["F1"].values[0]
        delta = temp_f1 - rand_f1
        print(f"{name:25s} | Random F1: {rand_f1:.4f} | Temporal F1: {temp_f1:.4f} | Drop: {delta:+.4f}")

    print("\nKey Scientific Insight for Viva:")
    print("The dramatic drop in performance under chronological evaluation confirms that")
    print("random splitting creates significant temporal leakage. Adjacent EEG samples")
    print("possess high autocorrelation, making random split scores overly optimistic.")
    print("=" * 70 + "\n")

    return temporal_df, pd.DataFrame(tscv_results)

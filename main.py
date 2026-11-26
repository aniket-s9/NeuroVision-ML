#!/usr/bin/env python3
"""
Master Pipeline Entry Point for EEG Eye State Machine Learning Project.

Usage:
    python main.py                  # Run complete end-to-end pipeline
    python main.py --skip-eda       # Skip visual EDA for faster training
"""

import argparse
import sys
import time
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE, RESULTS_DIR, MODELS_DIR
from src.data_loader import load_dataset
from src.eda import run_eda
from src.preprocessing import split_data, split_chronological, EEGFeatureEngineer
from src.models import get_baseline_models, get_advanced_models, get_ensemble_models
from src.evaluation import evaluate_single_model, cv_evaluate_model, plot_cv_summary
from src.temporal_analysis import run_temporal_investigation
from src.feature_selection import run_feature_selection
from src.unsupervised import run_unsupervised_and_pca
from src.tuning import run_tuning
from src.final_evaluation import run_final_evaluation


def parse_args():
    parser = argparse.ArgumentParser(description="EEG Eye State Machine Learning Pipeline")
    parser.add_argument("--skip-eda", action="store_true", help="Skip generating EDA visualization figures")
    return parser.parse_args()


def main():
    args = parse_args()
    start_total = time.time()

    print("=" * 75)
    print("   EEG EYE STATE MACHINE LEARNING PROJECT — COMPLETE PIPELINE")
    print("   UCI Machine Learning Repository (Dataset ID: 264)")
    print("=" * 75)

    # 1. Dataset Loading, Quality Validation & Artifact Cleaning
    print("\n[STEP 1/12] Loading and Validating Dataset...")
    df_raw, df = load_dataset()

    # 2. Exploratory Data Analysis
    if not args.skip_eda:
        print("\n[STEP 2/12] Generating Exploratory Data Analysis (EDA) Visualizations...")
        run_eda(df)
    else:
        print("\n[STEP 2/12] Skipping EDA (--skip-eda flag passed).")

    # 3. Data Preprocessing & Splitting
    print("\n[STEP 3/12] Preprocessing and Stratified Data Partitioning...")
    X, y, X_train, X_test, y_train, y_test = split_data(df, test_size=0.20)
    X_train_time, X_test_time, y_train_time, y_test_time = split_chronological(X, y, train_ratio=0.80)
    print(f"Stratified Training Set: {X_train.shape[0]} samples | Testing Set: {X_test.shape[0]} samples")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    all_results = []

    # 4. Baseline Models & Stratified CV
    print("\n[STEP 4/12] Evaluating Baseline Models (Holdout & 5-Fold Stratified CV)...")
    baseline_models = get_baseline_models()
    baseline_test_results = []
    baseline_cv_results = []

    for name, pipe in baseline_models.items():
        # Holdout test
        res, _, _ = evaluate_single_model(pipe, X_train, y_train, X_test, y_test, name)
        res["Category"] = "Baseline"
        res["Protocol"] = "Random Split"
        baseline_test_results.append(res)
        all_results.append(res)

        # Cross-validation
        cv_res, _ = cv_evaluate_model(clone(pipe), X_train, y_train, skf, name)
        baseline_cv_results.append(cv_res)
        print(f"  {name:22s} | Test F1: {res['F1']:.4f} | CV F1: {cv_res['CV F1 Mean']:.4f} ± {cv_res['CV F1 Std']:.4f}")

    baseline_df = pd.DataFrame(baseline_test_results)
    plot_cv_summary(pd.DataFrame(baseline_cv_results), filename="baseline_cv_comparison.png",
                    title="Baseline Models — 5-Fold Stratified CV")

    # 5. Temporal Leakage Investigation
    print("\n[STEP 5/12] Conducting Temporal Leakage Analysis...")
    temporal_df, tscv_df = run_temporal_investigation(baseline_models, X, y, baseline_df)
    all_results.extend(temporal_df.to_dict(orient="records"))

    # 6. Advanced Models
    print("\n[STEP 6/12] Evaluating Advanced Non-linear & Ensemble Classifiers...")
    advanced_models = get_advanced_models()
    advanced_cv_results = []

    for name, pipe in advanced_models.items():
        res, _, _ = evaluate_single_model(pipe, X_train, y_train, X_test, y_test, name)
        res["Category"] = "Advanced"
        res["Protocol"] = "Random Split"
        all_results.append(res)

        cv_res, _ = cv_evaluate_model(clone(pipe), X_train, y_train, skf, name)
        advanced_cv_results.append(cv_res)
        print(f"  {name:22s} | Test F1: {res['F1']:.4f} | CV F1: {cv_res['CV F1 Mean']:.4f} ± {cv_res['CV F1 Std']:.4f}")

    # 7. Feature Engineering Experiment (EEGFeatureEngineer inside sklearn Pipeline)
    print("\n[STEP 7/12] Testing Domain-Specific Feature Engineering (Hemisphere Asymmetry & Regional Stats)...")
    rf_orig_pipe = Pipeline([("model", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1))])
    rf_eng_pipe = Pipeline([
        ("features", EEGFeatureEngineer()),
        ("model", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1))
    ])
    cv_orig, _ = cv_evaluate_model(rf_orig_pipe, X_train, y_train, skf, "RF (Original 14)")
    cv_eng, _ = cv_evaluate_model(rf_eng_pipe, X_train, y_train, skf, "RF (Pipeline + Engineered)")
    print(f"  RF Original Features:   CV F1 = {cv_orig['CV F1 Mean']:.4f} ± {cv_orig['CV F1 Std']:.4f}")
    print(f"  RF Engineered Features: CV F1 = {cv_eng['CV F1 Mean']:.4f} ± {cv_eng['CV F1 Std']:.4f}")

    # 8. Feature Selection Experiment
    print("\n[STEP 8/12] Running Multi-Method Feature Selection (Filter, Model-Based, RFE)...")
    selected_rfe_features = run_feature_selection(X_train, y_train, skf)

    # 9. Ensemble Learning
    print("\n[STEP 9/12] Implementing Advanced Ensemble Architectures (Voting, Bagging, Stacking)...")
    ensemble_models = get_ensemble_models()
    for name, model in ensemble_models.items():
        res, _, _ = evaluate_single_model(model, X_train, y_train, X_test, y_test, name)
        res["Category"] = "Ensemble"
        res["Protocol"] = "Random Split"
        all_results.append(res)
        cv_res, _ = cv_evaluate_model(clone(model), X_train, y_train, skf, name)
        print(f"  {name:22s} | Test F1: {res['F1']:.4f} | CV F1: {cv_res['CV F1 Mean']:.4f} ± {cv_res['CV F1 Std']:.4f}")

    # 10. Unsupervised Learning & PCA
    print("\n[STEP 10/12] Performing Unsupervised Clustering (K-Means, DBSCAN, Agglomerative) & PCA...")
    run_unsupervised_and_pca(X, y, X_train, y_train, skf)

    # 11. Hyperparameter Tuning
    print("\n[STEP 11/12] Executing Hyperparameter Optimization via RandomizedSearchCV...")
    tuned_models = run_tuning(X_train, y_train, skf)

    # 12. Final Champion Evaluation, Dashboard & Serialization
    print("\n[STEP 12/12] Champion Model Selection, Final Diagnostics & Artifact Persistence...")
    best_model, dashboard_df = run_final_evaluation(
        tuned_models, all_results,
        X_train, y_train, X_test, y_test,
        X_train_time, y_train_time, X_test_time, y_test_time
    )

    elapsed_total = time.time() - start_total
    print("\n" + "=" * 75)
    print(f"PIPELINE RUN COMPLETED SUCCESSFULLY in {elapsed_total:.1f} seconds ({elapsed_total/60:.2f} mins).")
    print(f"Results Directory: {RESULTS_DIR}")
    print(f"Serialized Model:  {MODELS_DIR / 'best_model.joblib'}")
    print("=" * 75)


if __name__ == "__main__":
    main()

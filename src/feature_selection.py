"""
Feature Selection Module.
Compares Filter-based, Model-based, and Wrapper (RFE) methods.
"""

from functools import partial
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from src.config import RANDOM_STATE, RESULTS_DIR, FEATURE_COLS
from src.evaluation import cv_evaluate_model


def run_feature_selection(X_train, y_train, cv):
    """
    Execute comprehensive feature selection experiments on training fold using scikit-learn.
    """
    print("\n--- Running Feature Selection Experiments ---")

    # 1. Method A: Filter-Based Selection via SelectKBest
    mi_selector = SelectKBest(
        score_func=partial(mutual_info_classif, random_state=RANDOM_STATE), k=8
    ).fit(X_train, y_train)
    mi_series = pd.Series(mi_selector.scores_, index=FEATURE_COLS).sort_values(ascending=False)

    ftest_selector = SelectKBest(score_func=f_classif, k=8).fit(X_train, y_train)
    ftest_scores = pd.Series(ftest_selector.scores_, index=FEATURE_COLS).sort_values(ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    mi_series.plot(kind="barh", ax=axes[0], color="teal", edgecolor="black")
    axes[0].set_title("Mutual Information Ranking", fontweight="bold")
    axes[0].set_xlabel("MI Score")
    axes[0].invert_yaxis()

    ftest_scores.plot(kind="barh", ax=axes[1], color="coral", edgecolor="black")
    axes[1].set_title("ANOVA F-Test Ranking", fontweight="bold")
    axes[1].set_xlabel("F-Statistic")
    axes[1].invert_yaxis()

    plt.suptitle("Filter-Based Feature Selection (SelectKBest)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "filter_feature_selection.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("✓ Saved results/filter_feature_selection.png")

    # 2. Method B: Model-Based Selection (Gini & Permutation Importance)
    rf = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(X_train, y_train)
    gini_imp = pd.Series(rf.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)

    # Outer permutation_importance parallelizes with n_jobs=-1;
    # set inner rf.n_jobs=1 to avoid nested ThreadingBackend races.
    rf.set_params(n_jobs=1)
    perm_imp = permutation_importance(rf, X_train, y_train, n_repeats=10,
                                      random_state=RANDOM_STATE, n_jobs=-1)
    perm_series = pd.Series(perm_imp.importances_mean, index=FEATURE_COLS).sort_values(ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    gini_imp.plot(kind="barh", ax=axes[0], color="forestgreen", edgecolor="black")
    axes[0].set_title("Random Forest Gini Importance", fontweight="bold")
    axes[0].set_xlabel("Mean Decrease in Impurity")
    axes[0].invert_yaxis()

    perm_series.plot(kind="barh", ax=axes[1], color="darkorange", edgecolor="black")
    axes[1].set_title("Permutation Feature Importance", fontweight="bold")
    axes[1].set_xlabel("Mean Accuracy Degradation")
    axes[1].invert_yaxis()

    plt.suptitle("Model-Based Feature Importance", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "model_feature_importance.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("✓ Saved results/model_feature_importance.png")

    # 3. Method C: Recursive Feature Elimination (RFE)
    rfe_estimator = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
    rfe = RFE(estimator=rfe_estimator, n_features_to_select=8, step=1)
    rfe.fit(X_train, y_train)

    selected_features = list(rfe.get_feature_names_out())
    print(f"RFE Selected Features ({len(selected_features)}): {selected_features}")

    # Compare all 14 features vs RFE inside a scikit-learn Pipeline (leak-free CV)
    pipe_all = Pipeline([("model", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1))])
    pipe_rfe = Pipeline([
        ("select", RFE(
            estimator=RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=1),
            n_features_to_select=8, step=1
        )),
        ("model", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)),
    ])

    cv_all, _ = cv_evaluate_model(pipe_all, X_train, y_train, cv, "RF (All 14 Features)")
    cv_sel, _ = cv_evaluate_model(pipe_rfe, X_train, y_train, cv, "RF (Pipeline + RFE 8 Features)")

    print(f"  All 14 Features:      CV F1 = {cv_all['CV F1 Mean']:.4f} ± {cv_all['CV F1 Std']:.4f}")
    print(f"  Pipeline RFE (8):     CV F1 = {cv_sel['CV F1 Mean']:.4f} ± {cv_sel['CV F1 Std']:.4f}")
    print("Feature selection experiments completed.\n")
    return selected_features

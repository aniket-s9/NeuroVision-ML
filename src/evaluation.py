"""
Model Evaluation and Metric Computation Module.
"""

import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score
)
from sklearn.model_selection import cross_validate
from src.config import RESULTS_DIR


def _clone_with_single_inner_job(estimator):
    """Clone estimator and set any nested n_jobs parameters to 1 when outer CV uses n_jobs=-1."""
    cloned = clone(estimator)
    n_jobs_updates = {
        param: 1
        for param, val in cloned.get_params(deep=True).items()
        if (param == "n_jobs" or param.endswith("__n_jobs")) and val not in (None, 1)
    }
    if n_jobs_updates:
        cloned.set_params(**n_jobs_updates)
    return cloned


def evaluate_fitted_model(model, X_test, y_test, model_name="Model", train_time=0.0):
    """Score an already-fitted model on held-out test data."""
    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        try:
            y_prob = model.predict_proba(X_test)[:, 1]
        except Exception:
            y_prob = y_pred.astype(float)
    elif hasattr(model, "decision_function"):
        y_prob = model.decision_function(X_test)
    else:
        y_prob = y_pred.astype(float)

    metrics = {
        "Model": model_name,
        "Accuracy": float(accuracy_score(y_test, y_pred)),
        "Precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "F1": float(f1_score(y_test, y_pred, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_test, y_prob)),
        "Train Time (s)": round(train_time, 3)
    }
    return metrics, y_pred, y_prob


def evaluate_single_model(model, X_train, y_train, X_test, y_test, model_name="Model"):
    """
    Train a model on training fold, evaluate on held-out test fold, and return metrics.
    """
    start_time = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_time
    return evaluate_fitted_model(model, X_test, y_test, model_name=model_name, train_time=train_time)


def cv_evaluate_model(pipeline, X_train, y_train, cv, model_name="Model"):
    """
    Perform cross-validation. Dynamically adjusts scoring to handle models
    that lack probability estimation (e.g., Hard Voting).
    """
    has_prob = hasattr(pipeline, "predict_proba") or hasattr(pipeline, "decision_function")
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1"
    }
    if has_prob:
        scoring["roc_auc"] = "roc_auc"

    cv_estimator = _clone_with_single_inner_job(pipeline)
    start_time = time.time()
    cv_out = cross_validate(cv_estimator, X_train, y_train, cv=cv, scoring=scoring,
                            return_train_score=False, n_jobs=-1)
    cv_time = time.time() - start_time

    summary = {"Model": model_name}
    metrics = ["accuracy", "precision", "recall", "f1"]
    if has_prob:
        metrics.append("roc_auc")

    for metric in metrics:
        key = f"test_{metric}"
        summary[f"CV {metric.upper()} Mean"] = float(cv_out[key].mean())
        summary[f"CV {metric.upper()} Std"] = float(cv_out[key].std())

    if not has_prob:
        summary["CV ROC_AUC Mean"] = np.nan
        summary["CV ROC_AUC Std"] = np.nan

    summary["CV Time (s)"] = round(cv_time, 3)
    return summary, cv_out


def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix", ax=None):
    """
    Plot and style binary confusion matrix using sklearn ConfusionMatrixDisplay.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred,
        display_labels=["Open (0)", "Closed (1)"],
        cmap="Blues", ax=ax, colorbar=False
    )
    ax.set_title(title, fontweight="bold")
    return disp.confusion_matrix


def plot_cv_summary(cv_df, filename="baseline_cv_comparison.png", title="Model Cross-Validation Comparison"):
    """
    Plot grouped bar chart of cross-validation metrics.
    """
    metrics = ["CV ACCURACY Mean", "CV F1 Mean", "CV ROC_AUC Mean"]
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(cv_df))
    width = 0.25

    for i, metric in enumerate(metrics):
        if metric in cv_df.columns:
            std_col = metric.replace("Mean", "Std")
            err = cv_df[std_col] if std_col in cv_df.columns else None
            ax.bar(x + i * width, cv_df[metric], width,
                   label=metric.replace("CV ", "").replace(" Mean", ""),
                   yerr=err, capsize=3, alpha=0.85)

    ax.set_xticks(x + width)
    ax.set_xticklabels(cv_df["Model"], rotation=15, ha="right")
    ax.set_ylabel("Score")
    ax.set_title(title, fontweight="bold")
    ax.legend()
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved results/{filename}")

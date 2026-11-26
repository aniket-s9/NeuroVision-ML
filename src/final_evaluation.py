"""
Final Model Evaluation, Serialization, and Results Dashboard Module.
"""

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    PrecisionRecallDisplay, RocCurveDisplay,
    classification_report, confusion_matrix
)
from src.config import RESULTS_DIR, MODELS_DIR
from src.evaluation import evaluate_fitted_model, plot_confusion_matrix


def run_final_evaluation(tuned_models, all_results_list, X_train, y_train, X_test, y_test, X_train_time, y_train_time, X_test_time, y_test_time):
    """
    Evaluate tuned models, pick the champion model, generate final evaluation figures,
    export model_comparison_dashboard.csv, and save models/best_model.joblib.
    """
    print("\n" + "=" * 70)
    print("                FINAL CHAMPION MODEL EVALUATION")
    print("=" * 70)

    # Evaluate tuned models on held-out test set using shared scorer
    tuned_eval_results = []
    for name, model in tuned_models.items():
        res, _, _ = evaluate_fitted_model(model, X_test, y_test, model_name=name)
        res["Category"] = "Tuned"
        res["Protocol"] = "Random Split"
        tuned_eval_results.append(res)
        all_results_list.append(res)

    tuned_df = pd.DataFrame(tuned_eval_results).sort_values("F1", ascending=False)
    best_model_name = tuned_df.iloc[0]["Model"]
    best_model = tuned_models[best_model_name]
    print(f"✓ Selected Best Model: {best_model_name} (Test F1: {tuned_df.iloc[0]['F1']:.4f}, AUC: {tuned_df.iloc[0]['ROC-AUC']:.4f})")

    # Detailed test set predictions for champion model
    y_pred_best = best_model.predict(X_test)

    print(f"\nClassification Report ({best_model_name}):")
    print(classification_report(y_test, y_pred_best, target_names=["Eyes Open (0)", "Eyes Closed (1)"]))

    cm = confusion_matrix(y_test, y_pred_best)
    tn, fp, fn, tp = cm.ravel()
    print("Confusion Matrix Breakdown:")
    print(f"  True Negatives  (Open -> Open):     {tn}")
    print(f"  False Positives (Open -> Closed):   {fp}")
    print(f"  False Negatives (Closed -> Open):   {fn}")
    print(f"  True Positives  (Closed -> Closed): {tp}")

    # Plot Final Evaluation: Confusion Matrix, ROC, PR Curves using sklearn displays
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    plot_confusion_matrix(y_test, y_pred_best, title=f"{best_model_name} Confusion Matrix", ax=axes[0])

    RocCurveDisplay.from_estimator(best_model, X_test, y_test, plot_chance_level=True, ax=axes[1])
    axes[1].set_title(f"{best_model_name} — ROC Curve", fontweight="bold")

    PrecisionRecallDisplay.from_estimator(best_model, X_test, y_test, ax=axes[2])
    axes[2].set_title(f"{best_model_name} — Precision-Recall Curve", fontweight="bold")

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "final_model_evaluation.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("✓ Saved results/final_model_evaluation.png")

    # Chronological evaluation for the champion model
    best_time_model = clone(best_model)
    best_time_model.fit(X_train_time, y_train_time)
    y_pred_time = best_time_model.predict(X_test_time)
    print(f"\n{best_model_name} on Temporal Test Split:")
    print(classification_report(y_test_time, y_pred_time, target_names=["Eyes Open (0)", "Eyes Closed (1)"]))

    # Consolidate comparison dashboard
    dashboard_df = pd.DataFrame(all_results_list)
    dashboard_df = dashboard_df.sort_values("F1", ascending=False)
    csv_path = RESULTS_DIR / "model_comparison_dashboard.csv"
    dashboard_df.to_csv(csv_path, index=False)
    print(f"✓ Saved results/model_comparison_dashboard.csv")

    # Final comparison bar chart (Random Split models)
    random_models = dashboard_df[dashboard_df["Protocol"] == "Random Split"].drop_duplicates(subset="Model").copy()
    fig, ax = plt.subplots(figsize=(16, 8))
    x = np.arange(len(random_models))
    width = 0.18

    for i, (metric, color) in enumerate(zip(
        ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
        ["#3498db", "#e67e22", "#2ecc71", "#e74c3c", "#9b59b6"]
    )):
        if metric in random_models.columns:
            ax.bar(x + i * width, random_models[metric].values, width, label=metric,
                   color=color, alpha=0.85, edgecolor="white")

    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(random_models["Model"].values, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("Score")
    ax.set_title("Master Model Benchmark Dashboard (Random Split Protocol)", fontweight="bold", fontsize=13)
    ax.legend(loc="lower right")
    ax.set_ylim(0, 1.08)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "final_dashboard.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("✓ Saved results/final_dashboard.png")

    # Serialize champion model to disk
    model_save_path = MODELS_DIR / "best_model.joblib"
    joblib.dump(best_model, model_save_path)
    print(f"✓ Saved champion model to {model_save_path}")
    print("=" * 70 + "\n")
    return best_model, dashboard_df

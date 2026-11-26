"""
Exploratory Data Analysis (EDA) Module.
Generates comprehensive distribution and correlation visualizations.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_selection import r_regression
from src.config import RESULTS_DIR, TARGET_COL, FEATURE_COLS


def run_eda(df):
    """
    Generate all EDA figures and save to the results directory.
    """
    print("\n--- Running Exploratory Data Analysis (EDA) ---")
    sns.set_theme(style="whitegrid")
    features = [c for c in df.columns if c != TARGET_COL]

    # 1. Feature Histograms + KDE
    fig, axes = plt.subplots(4, 4, figsize=(18, 14))
    axes = axes.flatten()
    for i, col in enumerate(features):
        ax = axes[i]
        ax.hist(df[col], bins=50, density=True, alpha=0.6, color="steelblue", edgecolor="white")
        df[col].plot.kde(ax=ax, color="darkred", linewidth=1.5)
        ax.set_title(col, fontsize=11, fontweight="bold")
    for j in range(len(features), len(axes)):
        axes[j].set_visible(False)
    fig.suptitle("Feature Distributions (Histogram + KDE)", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "feature_histograms.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("✓ Saved results/feature_histograms.png")

    # 2. Feature Boxplots (Outlier Inspection)
    fig, axes = plt.subplots(4, 4, figsize=(18, 14))
    axes = axes.flatten()
    for i, col in enumerate(features):
        ax = axes[i]
        ax.boxplot(df[col].dropna(), vert=True, patch_artist=True,
                   boxprops=dict(facecolor="lightblue", color="navy"),
                   medianprops=dict(color="red", linewidth=2))
        ax.set_title(col, fontsize=11, fontweight="bold")
    for j in range(len(features), len(axes)):
        axes[j].set_visible(False)
    fig.suptitle("Feature Boxplots — Distributions & Residual Outliers", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "feature_boxplots.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("✓ Saved results/feature_boxplots.png")

    # 3. Target Distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    target_counts = df[TARGET_COL].value_counts().sort_index()
    colors = ["#2ecc71", "#e74c3c"]
    labels = ["Eyes Open (0)", "Eyes Closed (1)"]
    axes[0].bar(labels, target_counts.values, color=colors, edgecolor="black", alpha=0.85)
    for i, v in enumerate(target_counts.values):
        axes[0].text(i, v + 100, str(v), ha="center", fontweight="bold", fontsize=12)
    axes[0].set_title("Target Distribution — Count", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("Count")

    target_pct = df[TARGET_COL].value_counts(normalize=True).sort_index() * 100
    axes[1].pie(target_pct, labels=labels, colors=colors, autopct="%1.1f%%",
                startangle=90, textprops={"fontsize": 12}, explode=(0.03, 0.03))
    axes[1].set_title("Target Distribution — Percentage", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "target_distribution.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("✓ Saved results/target_distribution.png")

    # 4. Feature Distributions by Eye State (Boxplots)
    fig, axes = plt.subplots(4, 4, figsize=(20, 16))
    axes = axes.flatten()
    for i, col in enumerate(features):
        ax = axes[i]
        data_open = df[df[TARGET_COL] == 0][col]
        data_closed = df[df[TARGET_COL] == 1][col]
        bp = ax.boxplot([data_open, data_closed], tick_labels=["Open", "Closed"],
                        patch_artist=True, widths=0.6)
        bp["boxes"][0].set_facecolor("#2ecc71")
        bp["boxes"][1].set_facecolor("#e74c3c")
        for median in bp["medians"]:
            median.set(color="black", linewidth=2)
        ax.set_title(col, fontsize=11, fontweight="bold")
    for j in range(len(features), len(axes)):
        axes[j].set_visible(False)
    fig.suptitle("Feature Distributions Grouped by Eye State", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "features_by_target.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("✓ Saved results/features_by_target.png")

    # 5. Violin Plots for Selected Frontal & Occipital Features
    selected_violin = ["AF3", "F7", "FC5", "O1", "O2", "AF4"]
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()
    for i, col in enumerate(selected_violin):
        ax = axes[i]
        sns.violinplot(x=TARGET_COL, y=col, data=df, hue=TARGET_COL, palette=["#2ecc71", "#e74c3c"], ax=ax, legend=False)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Open (0)", "Closed (1)"])
        ax.set_title(col, fontsize=12, fontweight="bold")
    plt.suptitle("Violin Plots — Key Channels by Eye State", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "violin_plots.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("✓ Saved results/violin_plots.png")

    # 6. Feature Correlation Heatmap
    corr_matrix = df[features].corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, linewidths=0.5, ax=ax,
                cbar_kws={"label": "Pearson Correlation"},
                annot_kws={"size": 8})
    ax.set_title("EEG Feature Correlation Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "correlation_heatmap.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("✓ Saved results/correlation_heatmap.png")

    # 7. Feature Correlation with Target (via sklearn r_regression)
    feat_target_corr = pd.Series(
        r_regression(df[features], df[TARGET_COL]), index=features
    ).sort_values(key=abs, ascending=False)
    fig, ax = plt.subplots(figsize=(10, 6))
    bar_colors = ["#e74c3c" if v < 0 else "#2ecc71" for v in feat_target_corr.values]
    feat_target_corr.plot(kind="barh", color=bar_colors, edgecolor="black", ax=ax)
    ax.set_title("Pearson Correlation of EEG Channels with Eye State", fontsize=13, fontweight="bold")
    ax.set_xlabel("Correlation with eyeDetection")
    ax.axvline(0, color="black", linewidth=0.8)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "feature_target_correlation.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("✓ Saved results/feature_target_correlation.png")
    print("EDA completed successfully.\n")

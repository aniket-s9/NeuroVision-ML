"""
Unsupervised Learning and Dimensionality Reduction (PCA) Module.
Implements K-Means, DBSCAN, Agglomerative Clustering, and PCA.
Target variable is strictly excluded from clustering/PCA fitting.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score
from sklearn.metrics.cluster import contingency_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils import resample
from src.config import RANDOM_STATE, RESULTS_DIR
from src.evaluation import cv_evaluate_model


def run_unsupervised_and_pca(X, y, X_train, y_train, cv):
    """
    Execute unsupervised clustering and PCA dimensionality reduction experiments via scikit-learn.
    """
    print("\n--- Running Unsupervised Learning & PCA Experiments ---")

    # Scaled matrix via sklearn StandardScaler (used for silhouette and subsampled clustering)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 1. K-Means Elbow & Silhouette Analysis
    k_range = range(2, 11)
    inertias = []
    silhouette_scores_km = []

    for k in k_range:
        km_pipe = make_pipeline(
            StandardScaler(),
            KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10, max_iter=300)
        )
        labels = km_pipe.fit_predict(X)
        inertias.append(km_pipe.named_steps["kmeans"].inertia_)
        try:
            if len(np.unique(labels)) >= 2:
                sil = silhouette_score(X_scaled, labels, sample_size=min(3000, len(X_scaled)), random_state=RANDOM_STATE)
            else:
                sil = np.nan
        except Exception:
            sil = np.nan
        silhouette_scores_km.append(sil)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(list(k_range), inertias, "bo-", linewidth=2)
    axes[0].set_xlabel("Number of Clusters (K)")
    axes[0].set_ylabel("Inertia")
    axes[0].set_title("K-Means Elbow Method", fontweight="bold")

    valid_pairs = [(k, s) for k, s in zip(k_range, silhouette_scores_km) if not np.isnan(s)]
    if valid_pairs:
        val_k, val_s = zip(*valid_pairs)
        axes[1].plot(val_k, val_s, "ro-", linewidth=2)
    axes[1].set_xlabel("Number of Clusters (K)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_title("Silhouette Score vs. K", fontweight="bold")

    plt.suptitle("K-Means Cluster Optimization", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "kmeans_elbow_silhouette.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("✓ Saved results/kmeans_elbow_silhouette.png")

    # 2. K-Means K=2 vs True Labels (via sklearn PCA 2D pipeline)
    km2_pipe = make_pipeline(
        StandardScaler(),
        KMeans(n_clusters=2, random_state=RANDOM_STATE, n_init=10)
    )
    km2_labels = km2_pipe.fit_predict(X)

    pca_2d_pipe = make_pipeline(
        StandardScaler(),
        PCA(n_components=2, random_state=RANDOM_STATE)
    )
    X_pca_2d = pca_2d_pipe.fit_transform(X)
    pca_2d = pca_2d_pipe.named_steps["pca"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    scatter1 = axes[0].scatter(X_pca_2d[:, 0], X_pca_2d[:, 1], c=km2_labels, cmap="coolwarm", alpha=0.3, s=5)
    axes[0].set_title("K-Means Clusters (K=2)", fontweight="bold")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    plt.colorbar(scatter1, ax=axes[0], label="Cluster")

    scatter2 = axes[1].scatter(X_pca_2d[:, 0], X_pca_2d[:, 1], c=y.values, cmap="coolwarm", alpha=0.3, s=5)
    axes[1].set_title("True Eye State Labels", fontweight="bold")
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    plt.colorbar(scatter2, ax=axes[1], label="Eye State")

    plt.suptitle("K-Means Discovered Clusters vs. True Eye States (2D PCA)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "kmeans_vs_true_labels.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("✓ Saved results/kmeans_vs_true_labels.png")

    # Cluster alignment evaluation via sklearn metrics
    cm_cluster = contingency_matrix(y, km2_labels)
    ari = adjusted_rand_score(y, km2_labels)
    nmi = normalized_mutual_info_score(y, km2_labels)
    print(f"K-Means (K=2) Contingency Matrix (rows=Eye State [0,1], cols=Cluster [0,1]):\n{cm_cluster}")
    print(f"Cluster Alignment Metrics: ARI = {ari:.4f} | NMI = {nmi:.4f}\n")

    # 3. DBSCAN Density-Based Clustering (stratified subsample via sklearn.utils.resample)
    subsample_size = min(5000, len(X_scaled))
    X_sub = resample(
        X_scaled, n_samples=subsample_size, replace=False,
        random_state=RANDOM_STATE, stratify=y.values
    )

    print("DBSCAN Sensitivity Analysis:")
    for eps in [0.5, 1.0, 1.5, 2.0, 3.0]:
        db = DBSCAN(eps=eps, min_samples=10)
        db_labels = db.fit_predict(X_sub)
        n_clusters = len(set(db_labels)) - (1 if -1 in db_labels else 0)
        n_noise = int((db_labels == -1).sum())
        print(f"  eps={eps:3.1f} | Clusters: {n_clusters:2d} | Noise Points: {n_noise:4d} ({n_noise/subsample_size*100:.1f}%)")

    # 4. Agglomerative Hierarchical Clustering
    agg = AgglomerativeClustering(n_clusters=2, linkage="ward")
    agg_labels = agg.fit_predict(X_sub)
    agg_sil = silhouette_score(X_sub, agg_labels)
    print(f"Agglomerative Clustering (Ward, K=2) Silhouette: {agg_sil:.4f}")

    # 5. PCA Explained Variance Analysis via sklearn Pipeline
    pca_full_pipe = make_pipeline(StandardScaler(), PCA(random_state=RANDOM_STATE))
    pca_full_pipe.fit(X_train)
    explained_var = pca_full_pipe.named_steps["pca"].explained_variance_ratio_
    cum_var = np.cumsum(explained_var)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar(range(1, len(explained_var) + 1), explained_var, color="steelblue", edgecolor="black", alpha=0.8)
    axes[0].set_xlabel("Principal Component")
    axes[0].set_ylabel("Explained Variance Ratio")
    axes[0].set_title("Individual Explained Variance", fontweight="bold")
    axes[0].set_xticks(range(1, len(explained_var) + 1))

    axes[1].plot(range(1, len(cum_var) + 1), cum_var, "ro-", linewidth=2)
    axes[1].axhline(y=0.90, color="green", linestyle="--", label="90% Variance")
    axes[1].axhline(y=0.95, color="orange", linestyle="--", label="95% Variance")
    axes[1].axhline(y=0.99, color="red", linestyle="--", label="99% Variance")
    axes[1].set_xlabel("Number of Components")
    axes[1].set_ylabel("Cumulative Explained Variance")
    axes[1].set_title("Cumulative Explained Variance", fontweight="bold")
    axes[1].legend()
    axes[1].set_xticks(range(1, len(cum_var) + 1))

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "pca_explained_variance.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("✓ Saved results/pca_explained_variance.png")

    # 6. PCA 2D Visualization
    fig, ax = plt.subplots(figsize=(10, 7))
    scatter = ax.scatter(X_pca_2d[:, 0], X_pca_2d[:, 1], c=y.values, cmap="RdYlGn", alpha=0.3, s=5)
    ax.set_xlabel(f"PC1 ({pca_2d.explained_variance_ratio_[0]*100:.1f}% Variance)")
    ax.set_ylabel(f"PC2 ({pca_2d.explained_variance_ratio_[1]*100:.1f}% Variance)")
    ax.set_title("PCA 2D Projection — Coloured by Eye State", fontweight="bold", fontsize=13)
    plt.colorbar(scatter, label="Eye State (0=Open, 1=Closed)")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "pca_2d_visualization.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("✓ Saved results/pca_2d_visualization.png")

    # 7. PCA Classification Experiment (using native float variance threshold in sklearn PCA)
    print("\nPCA Dimensionality Reduction vs. Model Performance:")
    pipe_rf_orig = make_pipeline(RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1))
    cv_orig, _ = cv_evaluate_model(pipe_rf_orig, X_train, y_train, cv, "RF (14 Original Features)")
    print(f"  RF (14 Original Features): CV F1 = {cv_orig['CV F1 Mean']:.4f} ± {cv_orig['CV F1 Std']:.4f}")

    for target_var in [0.90, 0.95, 0.99]:
        pipe_pca_lr = make_pipeline(
            StandardScaler(),
            PCA(n_components=target_var, random_state=RANDOM_STATE),
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
        )
        n_comp = pipe_pca_lr.fit(X_train, y_train).named_steps["pca"].n_components_
        cv_pca_lr, _ = cv_evaluate_model(pipe_pca_lr, X_train, y_train, cv, f"LR + PCA ({n_comp} comp, {int(target_var*100)}%)")
        print(f"  LR + PCA ({n_comp} comp, {int(target_var*100)}% var): CV F1 = {cv_pca_lr['CV F1 Mean']:.4f} ± {cv_pca_lr['CV F1 Std']:.4f}")

    print("Unsupervised learning & PCA experiments completed.\n")

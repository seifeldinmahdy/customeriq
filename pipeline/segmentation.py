"""K-Means customer segmentation on RFM features."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from pipeline import PLOTS_DIR, SEGMENTS_JSON

logger = logging.getLogger(__name__)

SQL_RFM_FEATURES = """
SELECT
    customer_unique_id,
    recency_days,
    frequency,
    monetary,
    recency_score,
    frequency_score,
    monetary_score,
    rfm_segment,
    rfm_score
FROM rfm_scores
"""

SQL_CUSTOMER_STATE = """
SELECT customer_unique_id, customer_state
FROM master_orders
GROUP BY customer_unique_id, customer_state
"""

SQL_CREATE_SEGMENTS = """
CREATE OR REPLACE TABLE customer_segments AS
SELECT * FROM segments_computed
"""


def _auto_label_cluster(row: pd.Series) -> str:
    """Assign human-readable label from mean RFM scores."""
    r = row.get("mean_recency_score", row.get("recency_score", 3))
    f = row.get("mean_frequency_score", row.get("frequency_score", 3))
    m = row.get("mean_monetary_score", row.get("monetary_score", 3))
    if f >= 4 and m >= 4:
        return "Champions"
    if r >= 4 and f >= 3:
        return "Loyal Customers"
    if r >= 3 and f >= 2:
        return "Potential Loyalists"
    if r <= 2 and f <= 2:
        return "Lost"
    if r <= 3:
        return "At Risk"
    return "Developing"


def find_optimal_k(
    X_scaled: np.ndarray,
    k_range: range = range(2, 9),
) -> tuple[int, list[float], list[float]]:
    """
    Evaluate KMeans for k in range; return optimal k by silhouette score.

    Also returns inertia and silhouette lists for plotting.
    """
    inertias: list[float] = []
    silhouettes: list[float] = []

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=5, max_iter=100)
        labels = km.fit_predict(X_scaled)
        inertias.append(float(km.inertia_))
        silhouettes.append(float(silhouette_score(X_scaled, labels)))
        logger.info("k=%s: inertia=%.2f, silhouette=%.4f", k, inertias[-1], silhouettes[-1])

    best_idx = int(np.argmax(silhouettes))
    optimal_k = list(k_range)[best_idx]
    logger.info("Optimal k=%s (silhouette=%.4f)", optimal_k, silhouettes[best_idx])
    return optimal_k, inertias, silhouettes


def _save_elbow_plot(
    k_range: range,
    inertias: list[float],
    silhouettes: list[float],
    optimal_k: int,
    plots_dir: Path,
) -> None:
    """Save elbow and silhouette plots."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    ks = list(k_range)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(ks, inertias, "bo-")
    ax1.axvline(optimal_k, color="r", linestyle="--", label=f"optimal k={optimal_k}")
    ax1.set_xlabel("k")
    ax1.set_ylabel("Inertia")
    ax1.set_title("Elbow Plot")
    ax1.legend()

    ax2.plot(ks, silhouettes, "go-")
    ax2.axvline(optimal_k, color="r", linestyle="--")
    ax2.set_xlabel("k")
    ax2.set_ylabel("Silhouette Score")
    ax2.set_title("Silhouette by k")

    fig.tight_layout()
    fig.savefig(plots_dir / "kmeans_elbow.png", dpi=120)
    plt.close(fig)


def _save_cluster_plots(segments: pd.DataFrame, profiles: list[dict[str, Any]], plots_dir: Path) -> None:
    """Save scatter (R vs M) and radar charts per cluster."""
    fig, ax = plt.subplots(figsize=(10, 7))
    for cluster_id in sorted(segments["cluster_id"].unique()):
        mask = segments["cluster_id"] == cluster_id
        ax.scatter(
            segments.loc[mask, "recency_days"],
            segments.loc[mask, "monetary"],
            s=segments.loc[mask, "frequency"].clip(1, 20) * 8,
            alpha=0.4,
            label=f"Cluster {cluster_id}",
        )
    ax.set_xlabel("Recency (days)")
    ax.set_ylabel("Monetary (BRL)")
    ax.set_title("Recency vs Monetary (size = frequency)")
    ax.legend(markerscale=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "cluster_scatter.png", dpi=120)
    plt.close(fig)

    categories = ["recency_score", "frequency_score", "monetary_score"]
    n = len(profiles)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows), subplot_kw=dict(polar=True))
    axes_flat = np.atleast_1d(axes).flatten()

    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]

    for i, prof in enumerate(profiles):
        ax = axes_flat[i]
        values = [prof["mean_recency_score"], prof["mean_frequency_score"], prof["mean_monetary_score"]]
        values += values[:1]
        ax.plot(angles, values, "o-", linewidth=2)
        ax.fill(angles, values, alpha=0.25)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(["R", "F", "M"])
        ax.set_title(prof["segment_name"], size=10)
        ax.set_ylim(0, 5.5)

    for j in range(len(profiles), len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.tight_layout()
    fig.savefig(plots_dir / "cluster_radar.png", dpi=120)
    plt.close(fig)


def build_cluster_profiles(
    segments: pd.DataFrame,
    states: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Compute per-cluster statistics and auto labels."""
    merged = segments.merge(states, on="customer_unique_id", how="left")
    profiles: list[dict[str, Any]] = []

    for cluster_id in sorted(segments["cluster_id"].unique()):
        mask = merged["cluster_id"] == cluster_id
        sub = merged.loc[mask]
        mean_scores = {
            "mean_recency_score": float(sub["recency_score"].mean()),
            "mean_frequency_score": float(sub["frequency_score"].mean()),
            "mean_monetary_score": float(sub["monetary_score"].mean()),
        }
        label = _auto_label_cluster(pd.Series(mean_scores))
        top_state = (
            sub["customer_state"].mode().iloc[0]
            if "customer_state" in sub.columns and len(sub) > 0
            else "N/A"
        )
        profiles.append(
            {
                "cluster_id": int(cluster_id),
                "segment_name": label,
                "size": int(mask.sum()),
                "avg_recency_days": float(sub["recency_days"].mean()),
                "avg_frequency": float(sub["frequency"].mean()),
                "avg_monetary": float(sub["monetary"].mean()),
                "mean_recency_score": mean_scores["mean_recency_score"],
                "mean_frequency_score": mean_scores["mean_frequency_score"],
                "mean_monetary_score": mean_scores["mean_monetary_score"],
                "dominant_state": top_state,
                "top_states": sub["customer_state"].value_counts().head(3).index.tolist()
                if "customer_state" in sub.columns
                else [],
            }
        )
    return profiles


def run_segmentation(conn: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """
    Run K-Means segmentation; persist customer_segments table and profiles JSON.
    """
    logger.info("Running K-Means segmentation...")
    rfm = conn.execute(SQL_RFM_FEATURES).fetchdf()
    states = conn.execute(SQL_CUSTOMER_STATE).fetchdf()

    feature_cols = ["recency_score", "frequency_score", "monetary_score"]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(rfm[feature_cols])

    sample_n = min(15_000, len(rfm))
    sample_idx = rfm.sample(n=sample_n, random_state=42).index.to_numpy()
    X_sample = X_scaled[sample_idx]
    optimal_k, inertias, silhouettes = find_optimal_k(X_sample)
    _save_elbow_plot(range(2, 9), inertias, silhouettes, optimal_k, PLOTS_DIR)

    km = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    rfm["cluster_id"] = km.fit_predict(X_scaled)
    profiles = build_cluster_profiles(rfm, states)

    name_map = {p["cluster_id"]: p["segment_name"] for p in profiles}
    rfm["segment_name"] = rfm["cluster_id"].map(name_map)

    conn.register("segments_computed", rfm)
    conn.execute(SQL_CREATE_SEGMENTS)

    SEGMENTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    with SEGMENTS_JSON.open("w") as f:
        json.dump(profiles, f, indent=2)

    _save_cluster_plots(rfm, profiles, PLOTS_DIR)

    logger.info("Segmentation complete: %s clusters, %s customers", optimal_k, len(rfm))
    print("\n--- Cluster profiles ---")
    for p in profiles:
        print(
            f"  {p['segment_name']} (k={p['cluster_id']}): "
            f"n={p['size']}, avg_monetary={p['avg_monetary']:.2f}"
        )

    return rfm, profiles

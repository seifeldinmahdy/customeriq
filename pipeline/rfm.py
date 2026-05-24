"""RFM analysis with quintile scoring and segment labels."""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from pipeline import PLOTS_DIR, SNAPSHOT_DATE

logger = logging.getLogger(__name__)

SQL_RFM_BASE = f"""
SELECT
    customer_unique_id,
    DATE_DIFF(
        'day',
        MAX(CAST(order_purchase_timestamp AS DATE)),
        DATE '{SNAPSHOT_DATE}'
    ) AS recency_days,
    COUNT(DISTINCT order_id) AS frequency,
    SUM(order_value) AS monetary
FROM master_orders
GROUP BY customer_unique_id
"""

SQL_CREATE_RFM_VIEW = """
CREATE OR REPLACE TABLE rfm_scores AS
SELECT * FROM rfm_computed
"""


def _quintile_score(series: pd.Series, ascending: bool = True) -> pd.Series:
    """Assign scores 1-5 via quintile binning (5 = best)."""
    ranks = series.rank(method="first", ascending=ascending)
    try:
        return pd.qcut(ranks, 5, labels=[1, 2, 3, 4, 5]).astype(int)
    except ValueError:
        return pd.cut(ranks, 5, labels=[1, 2, 3, 4, 5]).astype(int)


def assign_rfm_segment(score: int) -> str:
    """Map combined RFM score to segment label."""
    if score >= 13:
        return "Champions"
    if score >= 10:
        return "Loyal Customers"
    if score >= 8:
        return "Potential Loyalists"
    if score >= 5:
        return "At Risk"
    return "Lost"


def compute_rfm(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """
    Compute RFM metrics, scores, and segments; persist to DuckDB.

    Returns the full RFM DataFrame.
    """
    logger.info("Computing RFM scores (snapshot=%s)...", SNAPSHOT_DATE)
    base = conn.execute(SQL_RFM_BASE).fetchdf()

    base["recency_score"] = _quintile_score(base["recency_days"], ascending=True)
    base["frequency_score"] = _quintile_score(base["frequency"], ascending=False)
    base["monetary_score"] = _quintile_score(base["monetary"], ascending=False)
    base["rfm_score"] = (
        base["recency_score"] + base["frequency_score"] + base["monetary_score"]
    )
    base["rfm_segment"] = base["rfm_score"].apply(assign_rfm_segment)

    conn.register("rfm_computed", base)
    conn.execute(SQL_CREATE_RFM_VIEW)

    logger.info("RFM table saved: %s customers", len(base))
    print("\n--- RFM segment distribution ---")
    print(base["rfm_segment"].value_counts().to_string())

    return base


def _save_rfm_plots(rfm: pd.DataFrame, plots_dir: Path) -> None:
    """Generate RFM distribution heatmap, segment bar chart, and box plot."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    pivot = rfm.groupby(["recency_score", "frequency_score"])["monetary_score"].mean().unstack()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlOrRd", ax=ax)
    ax.set_title("RFM Score Heatmap (Avg Monetary Score)")
    fig.tight_layout()
    fig.savefig(plots_dir / "rfm_heatmap.png", dpi=120)
    plt.close(fig)

    seg_counts = rfm["rfm_segment"].value_counts()
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = sns.color_palette("Set2", len(seg_counts))
    seg_counts.plot(kind="bar", ax=ax, color=colors)
    ax.set_title("RFM Segment Sizes")
    ax.set_ylabel("Customers")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(plots_dir / "rfm_segment_sizes.png", dpi=120)
    plt.close(fig)

    order = ["Champions", "Loyal Customers", "Potential Loyalists", "At Risk", "Lost"]
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(
        data=rfm,
        x="rfm_segment",
        y="monetary",
        order=[s for s in order if s in rfm["rfm_segment"].unique()],
        ax=ax,
    )
    ax.set_title("Monetary Value by RFM Segment")
    ax.set_ylabel("Total Spend (BRL)")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(plots_dir / "rfm_monetary_by_segment.png", dpi=120)
    plt.close(fig)

    logger.info("RFM plots saved to %s", plots_dir)


def run_rfm_analysis(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Run full RFM pipeline including plots."""
    rfm = compute_rfm(conn)
    _save_rfm_plots(rfm, PLOTS_DIR)
    return rfm

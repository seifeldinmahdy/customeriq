"""Cohort retention analysis."""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from pipeline import PLOTS_DIR

logger = logging.getLogger(__name__)

SQL_COHORT_ORDERS = """
WITH customer_first AS (
    SELECT
        customer_unique_id,
        DATE_TRUNC(
            'month',
            MIN(CAST(order_purchase_timestamp AS TIMESTAMP))
        ) AS cohort_month
    FROM master_orders
    GROUP BY customer_unique_id
),
order_months AS (
    SELECT
        m.customer_unique_id,
        cf.cohort_month,
        DATE_TRUNC('month', CAST(m.order_purchase_timestamp AS TIMESTAMP)) AS order_month
    FROM master_orders m
    JOIN customer_first cf ON m.customer_unique_id = cf.customer_unique_id
)
SELECT
    cohort_month,
    customer_unique_id,
    order_month,
    DATE_DIFF('month', cohort_month, order_month) AS period_index
FROM order_months
"""


def build_cohort_matrix(conn: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, dict[str, float]]:
    """
    Build cohort retention matrix and summary metrics.

    Returns (retention_pct_matrix, summary_stats).
    """
    logger.info("Building cohort retention matrix...")
    orders = conn.execute(SQL_COHORT_ORDERS).fetchdf()
    orders["cohort_month"] = pd.to_datetime(orders["cohort_month"])
    orders["order_month"] = pd.to_datetime(orders["order_month"])

    cohort_sizes = (
        orders.groupby("cohort_month")["customer_unique_id"]
        .nunique()
        .rename("cohort_size")
    )

    active = (
        orders.groupby(["cohort_month", "period_index"])["customer_unique_id"]
        .nunique()
        .reset_index(name="active_customers")
    )
    active = active.merge(
        cohort_sizes.reset_index(),
        on="cohort_month",
    )
    active["retention_rate"] = active["active_customers"] / active["cohort_size"]

    matrix = active.pivot(
        index="cohort_month",
        columns="period_index",
        values="retention_rate",
    )
    matrix.index = matrix.index.strftime("%Y-%m")

    summary: dict[str, float] = {}
    for period, label in [(1, "month_1"), (3, "month_3"), (6, "month_6")]:
        if period in matrix.columns:
            summary[label] = float(matrix[period].mean())

    logger.info(
        "Cohort retention — M1: %.1f%%, M3: %.1f%%, M6: %.1f%%",
        summary.get("month_1", 0) * 100,
        summary.get("month_3", 0) * 100,
        summary.get("month_6", 0) * 100,
    )
    print("\n--- Cohort retention summary ---")
    for k, v in summary.items():
        print(f"  {k}: {v:.2%}")

    return matrix, summary


def save_cohort_heatmap(matrix: pd.DataFrame, plots_dir: Path) -> None:
    """Save cohort retention heatmap to outputs/plots."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    display = matrix.iloc[:, :13].copy()

    fig, ax = plt.subplots(figsize=(14, 10))
    sns.heatmap(
        display,
        annot=True,
        fmt=".0%",
        cmap="Blues",
        vmin=0,
        vmax=1,
        ax=ax,
    )
    ax.set_title("Cohort Retention (% of cohort active)")
    ax.set_xlabel("Months since first order")
    ax.set_ylabel("Cohort month")
    fig.tight_layout()
    fig.savefig(plots_dir / "cohort_heatmap.png", dpi=120)
    plt.close(fig)
    logger.info("Cohort heatmap saved")


def run_cohort_analysis(
    conn: duckdb.DuckDBPyConnection,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Run cohort analysis and save heatmap."""
    matrix, summary = build_cohort_matrix(conn)
    save_cohort_heatmap(matrix, PLOTS_DIR)
    return matrix, summary

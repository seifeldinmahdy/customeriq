"""DuckDB SQL analytics — all aggregations via SQL, not pandas."""

from __future__ import annotations

import logging

import duckdb
import pandas as pd

logger = logging.getLogger(__name__)

SQL_REVENUE_BY_MONTH = """
SELECT
    DATE_TRUNC('month', CAST(order_purchase_timestamp AS TIMESTAMP)) AS month,
    SUM(order_value) AS gmv,
    COUNT(DISTINCT order_id) AS order_count,
    ROUND(SUM(order_value) / COUNT(DISTINCT order_id), 2) AS avg_order_value
FROM master_orders
GROUP BY 1
ORDER BY 1
"""

SQL_REVENUE_BY_CATEGORY = """
SELECT
    COALESCE(t.product_category_name_english, p.product_category_name) AS category,
    SUM(oi.price) AS revenue,
    COUNT(DISTINCT oi.order_id) AS order_count
FROM order_items oi
JOIN products p ON oi.product_id = p.product_id
LEFT JOIN category_translation t
    ON p.product_category_name = t.product_category_name
JOIN orders o ON oi.order_id = o.order_id
WHERE o.order_status = 'delivered'
GROUP BY 1
ORDER BY revenue DESC
LIMIT 15
"""

SQL_REVENUE_BY_STATE = """
SELECT
    customer_state AS state,
    SUM(order_value) AS gmv,
    COUNT(DISTINCT order_id) AS order_count
FROM master_orders
GROUP BY 1
ORDER BY gmv DESC
"""

SQL_SELLER_PERFORMANCE = """
WITH seller_metrics AS (
    SELECT
        oi.seller_id,
        SUM(oi.price) AS revenue,
        AVG(r.review_score) AS avg_review_score,
        AVG(
            DATE_DIFF(
                'day',
                CAST(o.order_purchase_timestamp AS DATE),
                CAST(o.order_delivered_customer_date AS DATE)
            )
        ) AS avg_delivery_days
    FROM order_items oi
    JOIN orders o ON oi.order_id = o.order_id
    LEFT JOIN order_reviews r ON o.order_id = r.order_id
    WHERE o.order_status = 'delivered'
    GROUP BY oi.seller_id
)
SELECT * FROM seller_metrics
ORDER BY revenue DESC
"""

SQL_DELIVERY_ANALYSIS = """
SELECT
    customer_state AS state,
    ROUND(AVG(delivery_days), 2) AS avg_delivery_days,
    ROUND(
        100.0 * SUM(
            CASE
                WHEN CAST(order_delivered_customer_date AS DATE)
                     <= CAST(order_estimated_delivery_date AS DATE)
                THEN 1 ELSE 0
            END
        ) / COUNT(*),
        2
    ) AS on_time_pct,
    ROUND(
        100.0 * SUM(
            CASE
                WHEN CAST(order_delivered_customer_date AS DATE)
                     > CAST(order_estimated_delivery_date AS DATE)
                THEN 1 ELSE 0
            END
        ) / COUNT(*),
        2
    ) AS late_pct
FROM master_orders
WHERE delivery_days IS NOT NULL
GROUP BY 1
ORDER BY avg_delivery_days
"""

SQL_PAYMENT_METHODS = """
SELECT
    payment_type,
    COUNT(*) AS payment_count,
    ROUND(AVG(payment_installments), 2) AS avg_installments,
    SUM(payment_value) AS total_value
FROM order_payments
GROUP BY 1
ORDER BY payment_count DESC
"""

SQL_REVIEW_DISTRIBUTION = """
SELECT review_score, COUNT(*) AS review_count
FROM order_reviews
GROUP BY 1
ORDER BY 1
"""

SQL_REVIEW_BY_CATEGORY = """
SELECT
    COALESCE(t.product_category_name_english, p.product_category_name) AS category,
    ROUND(AVG(r.review_score), 2) AS avg_review_score,
    COUNT(*) AS review_count
FROM order_reviews r
JOIN order_items oi ON r.order_id = oi.order_id
JOIN products p ON oi.product_id = p.product_id
LEFT JOIN category_translation t
    ON p.product_category_name = t.product_category_name
GROUP BY 1
HAVING COUNT(*) >= 50
ORDER BY avg_review_score DESC
"""

SQL_CUSTOMER_GEOGRAPHY = """
SELECT
    customer_state AS state,
    COUNT(DISTINCT customer_unique_id) AS customer_count,
    SUM(order_value) AS gmv
FROM master_orders
GROUP BY 1
ORDER BY gmv DESC
"""


def _query(conn: duckdb.DuckDBPyConnection, sql: str) -> pd.DataFrame:
    """Execute SQL and return pandas DataFrame."""
    return conn.execute(sql).fetchdf()


def revenue_by_month(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Monthly GMV trend, order count, and average order value."""
    return _query(conn, SQL_REVENUE_BY_MONTH)


def revenue_by_category(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Top 15 product categories by revenue and order count."""
    return _query(conn, SQL_REVENUE_BY_CATEGORY)


def revenue_by_state(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """GMV by Brazilian state for choropleth map."""
    return _query(conn, SQL_REVENUE_BY_STATE)


def seller_performance(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Top and bottom 20 sellers by revenue, review score, delivery time."""
    df = _query(conn, SQL_SELLER_PERFORMANCE)
    top = df.head(20).assign(rank_type="top")
    bottom = df.tail(20).assign(rank_type="bottom")
    return pd.concat([top, bottom], ignore_index=True)


def delivery_analysis(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Average delivery days by state and on-time vs late delivery rates."""
    return _query(conn, SQL_DELIVERY_ANALYSIS)


def payment_methods(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Payment type breakdown and installment patterns."""
    return _query(conn, SQL_PAYMENT_METHODS)


def review_distribution(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Review score distribution."""
    return _query(conn, SQL_REVIEW_DISTRIBUTION)


def review_by_category(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Average review score by product category."""
    return _query(conn, SQL_REVIEW_BY_CATEGORY)


def customer_geography(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Customer count and GMV by state."""
    return _query(conn, SQL_CUSTOMER_GEOGRAPHY)


def run_all_analytics(conn: duckdb.DuckDBPyConnection) -> dict[str, pd.DataFrame]:
    """Run all SQL analytics functions and log sample outputs."""
    logger.info("Running SQL analytics...")
    results = {
        "revenue_by_month": revenue_by_month(conn),
        "revenue_by_category": revenue_by_category(conn),
        "revenue_by_state": revenue_by_state(conn),
        "seller_performance": seller_performance(conn),
        "delivery_analysis": delivery_analysis(conn),
        "payment_methods": payment_methods(conn),
        "review_distribution": review_distribution(conn),
        "review_by_category": review_by_category(conn),
        "customer_geography": customer_geography(conn),
    }
    for name, df in results.items():
        logger.info("%s: %s rows", name, len(df))
        print(f"\n--- {name} (sample) ---")
        print(df.head(3).to_string(index=False))
    return results

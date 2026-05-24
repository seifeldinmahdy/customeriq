"""Load Olist CSVs into DuckDB and create derived views."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from pipeline import DATA_RAW, SNAPSHOT_DATE

logger = logging.getLogger(__name__)

TABLE_FILES: dict[str, str] = {
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

SQL_MASTER_ORDERS = """
CREATE OR REPLACE VIEW master_orders AS
SELECT
    o.order_id,
    o.customer_id,
    c.customer_unique_id,
    c.customer_state,
    c.customer_city,
    o.order_status,
    o.order_purchase_timestamp,
    o.order_delivered_customer_date,
    o.order_estimated_delivery_date,
    SUM(oi.price) AS order_value,
    SUM(oi.freight_value) AS freight_value,
    COUNT(oi.order_item_id) AS item_count,
    AVG(r.review_score) AS avg_review_score,
    p.payment_type,
    SUM(p.payment_value) AS payment_value,
    DATE_DIFF(
        'day',
        CAST(o.order_purchase_timestamp AS DATE),
        CAST(o.order_delivered_customer_date AS DATE)
    ) AS delivery_days
FROM orders o
JOIN customers c ON o.customer_id = c.customer_id
LEFT JOIN order_items oi ON o.order_id = oi.order_id
LEFT JOIN order_reviews r ON o.order_id = r.order_id
LEFT JOIN order_payments p ON o.order_id = p.order_id
WHERE o.order_status = 'delivered'
GROUP BY
    o.order_id,
    o.customer_id,
    c.customer_unique_id,
    c.customer_state,
    c.customer_city,
    o.order_status,
    o.order_purchase_timestamp,
    o.order_delivered_customer_date,
    o.order_estimated_delivery_date,
    p.payment_type
"""

SQL_NULL_STATS = """
SELECT
    column_name,
    COUNT(*) FILTER (WHERE {col} IS NULL) * 100.0 / COUNT(*) AS null_pct
FROM {table}
"""


def load_csvs_into_duckdb(
    conn: duckdb.DuckDBPyConnection,
    raw_dir: Path,
) -> None:
    """Load all 9 CSV files as DuckDB tables."""
    for table_name, filename in TABLE_FILES.items():
        path = raw_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing required file: {path}")
        logger.info("Loading table %s from %s", table_name, filename)
        conn.execute(
            f"""
            CREATE OR REPLACE TABLE {table_name} AS
            SELECT * FROM read_csv_auto(?, header=true)
            """,
            [str(path)],
        )


def run_data_quality_checks(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """
    Run data quality checks and print report.

    Returns summary DataFrame with row counts and key metrics.
    """
    report_rows: list[dict[str, Any]] = []

    for table_name in TABLE_FILES:
        row_count = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
        cols = conn.execute(f"DESCRIBE {table_name}").fetchdf()
        null_info: list[str] = []
        for col in cols["column_name"].tolist():
            null_pct = conn.execute(
                f"""
                SELECT ROUND(
                    100.0 * SUM(CASE WHEN "{col}" IS NULL THEN 1 ELSE 0 END) / COUNT(*),
                    2
                )
                FROM {table_name}
                """
            ).fetchone()[0]
            if null_pct and null_pct > 0:
                null_info.append(f"{col}={null_pct}%")

        report_rows.append(
            {
                "table": table_name,
                "row_count": row_count,
                "columns_with_nulls": ", ".join(null_info[:5]) or "none",
            }
        )
        logger.info(
            "DQ [%s]: rows=%s, nulls=%s",
            table_name,
            row_count,
            null_info[:3] if null_info else "none",
        )

    dup_orders = conn.execute(
        "SELECT COUNT(*) - COUNT(DISTINCT order_id) FROM orders"
    ).fetchone()[0]
    dup_customers = conn.execute(
        "SELECT COUNT(*) - COUNT(DISTINCT customer_id) FROM customers"
    ).fetchone()[0]

    date_range = conn.execute(
        """
        SELECT
            MIN(CAST(order_purchase_timestamp AS DATE)) AS min_date,
            MAX(CAST(order_purchase_timestamp AS DATE)) AS max_date
        FROM orders
        """
    ).fetchdf()

    logger.info("Duplicate order_ids: %s", dup_orders)
    logger.info("Duplicate customer_ids: %s", dup_customers)
    logger.info(
        "Order date range: %s to %s",
        date_range["min_date"].iloc[0],
        date_range["max_date"].iloc[0],
    )

    report = pd.DataFrame(report_rows)
    print("\n=== DATA QUALITY REPORT ===")
    print(report.to_string(index=False))
    print(f"\nDuplicate order_ids: {dup_orders}")
    print(f"Duplicate customer_ids: {dup_customers}")
    print(
        f"Order date range: {date_range['min_date'].iloc[0]} "
        f"to {date_range['max_date'].iloc[0]}"
    )
    print(f"Snapshot date (analysis): {SNAPSHOT_DATE}\n")
    return report


def create_master_view(conn: duckdb.DuckDBPyConnection) -> int:
    """Create master_orders view and return row count."""
    conn.execute(SQL_MASTER_ORDERS)
    count = conn.execute("SELECT COUNT(*) FROM master_orders").fetchone()[0]
    logger.info("master_orders view created with %s rows", count)
    return count


def initialize_database(raw_dir: Path | None = None) -> duckdb.DuckDBPyConnection:
    """
    Load CSVs, run quality checks, and create master_orders view.

    Returns an in-memory DuckDB connection.
    """
    raw = raw_dir or DATA_RAW
    conn = duckdb.connect(database=":memory:")
    load_csvs_into_duckdb(conn, raw)
    run_data_quality_checks(conn)
    create_master_view(conn)
    return conn

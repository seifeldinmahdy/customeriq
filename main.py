"""CustomerIQ entrypoint: run pipeline then launch dashboard."""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import duckdb
from dotenv import load_dotenv

# Ensure project root is on path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.download import verify_or_download
from pipeline import OUTPUTS
from pipeline import cohort as cohort_mod
from pipeline import churn as churn_mod
from pipeline import loader as loader_mod
from pipeline import narratives as narratives_mod
from pipeline import rfm as rfm_mod
from pipeline import segmentation as segmentation_mod
from pipeline import sql_analytics as sql_mod

DB_PATH = OUTPUTS / "customeriq.duckdb"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("customeriq")


def persist_database(conn: duckdb.DuckDBPyConnection, path: Path) -> None:
    """Export in-memory DuckDB to disk for dashboard access."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    conn.execute(f"EXPORT DATABASE '{path}' (FORMAT PARQUET)")
    logger.info("Database exported to %s", path)


def persist_database_tables(conn: duckdb.DuckDBPyConnection, path: Path) -> None:
    """Attach and copy all tables to a file-backed DuckDB database."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    file_conn = duckdb.connect(str(path))
    for table in ["rfm_scores", "customer_segments", "master_orders"]:
        try:
            df = conn.execute(f"SELECT * FROM {table}").fetchdf()
            file_conn.register("_tmp", df)
            file_conn.execute(f"CREATE TABLE {table} AS SELECT * FROM _tmp")
        except Exception as exc:
            logger.warning("Could not persist table %s: %s", table, exc)

    for name in loader_mod.TABLE_FILES:
        try:
            df = conn.execute(f"SELECT * FROM {name}").fetchdf()
            file_conn.register("_tmp", df)
            file_conn.execute(f"CREATE TABLE {name} AS SELECT * FROM _tmp")
        except Exception:
            pass

    file_conn.close()
    logger.info("Database persisted to %s", path)


def run(pipeline_only: bool = False) -> duckdb.DuckDBPyConnection:
    """
    Execute the full CustomerIQ pipeline with timed stages.

    Returns the DuckDB connection. Launches dashboard unless pipeline_only=True.
    """
    load_dotenv()
    t_total = time.perf_counter()

    def stage(name: str, func, *args, **kwargs):
        t0 = time.perf_counter()
        logger.info("=== Stage: %s ===", name)
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - t0
        logger.info("=== Completed %s in %.1fs ===", name, elapsed)
        return result

    stage("Download/verify data", verify_or_download)
    conn = stage("Load DuckDB", loader_mod.initialize_database)

    stage("SQL analytics", sql_mod.run_all_analytics, conn)
    stage("RFM analysis", rfm_mod.run_rfm_analysis, conn)
    cohort_matrix, cohort_summary = stage("Cohort analysis", cohort_mod.run_cohort_analysis, conn)

    segments_df, profiles = stage("K-Means segmentation", segmentation_mod.run_segmentation, conn)
    model, churn_stats, metrics, enriched = stage("Churn prediction", churn_mod.train_churn_model, conn)
    profiles = stage("LLM narratives", narratives_mod.run_narratives, conn, profiles)

    stage("Persist database", persist_database_tables, conn, DB_PATH)

    total = time.perf_counter() - t_total
    logger.info("Pipeline finished in %.1fs", total)
    print(f"\n{'=' * 50}")
    print(f"CustomerIQ pipeline complete in {total:.1f}s")
    print(f"Churn model ROC-AUC: {metrics.get('roc_auc', 0):.4f}")
    print(f"Database: {DB_PATH}")
    print(f"{'=' * 50}\n")

    if not pipeline_only:
        from dashboard.app import run_dashboard

        run_dashboard()

    return conn


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CustomerIQ pipeline and dashboard")
    parser.add_argument(
        "--pipeline-only",
        action="store_true",
        help="Run pipeline without launching dashboard",
    )
    args = parser.parse_args()
    run(pipeline_only=args.pipeline_only)

"""Shared data access for Dash dashboard."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import duckdb
import joblib
import pandas as pd

from pipeline import OUTPUTS, PROJECT_ROOT, SEGMENTS_JSON
from pipeline import cohort as cohort_mod
from pipeline import sql_analytics as sql_mod

DB_PATH = OUTPUTS / "customeriq.duckdb"
MODEL_PATH = OUTPUTS / "models" / "churn_model.pkl"

_cache: dict[str, Any] = {}


def get_connection() -> duckdb.DuckDBPyConnection:
    """Return DuckDB connection (cached)."""
    if "conn" not in _cache:
        if not DB_PATH.exists():
            raise FileNotFoundError(
                f"Database not found at {DB_PATH}. Run the pipeline first: python main.py"
            )
        _cache["conn"] = duckdb.connect(str(DB_PATH), read_only=True)
    return _cache["conn"]


def load_segments() -> list[dict[str, Any]]:
    """Load segment profiles with LLM narratives."""
    if "segments" not in _cache:
        if SEGMENTS_JSON.exists():
            with SEGMENTS_JSON.open() as f:
                _cache["segments"] = json.load(f)
        else:
            _cache["segments"] = []
    return _cache["segments"]


def load_analytics() -> dict[str, pd.DataFrame]:
    """Load all SQL analytics DataFrames."""
    if "analytics" not in _cache:
        conn = get_connection()
        _cache["analytics"] = {
            "revenue_by_month": sql_mod.revenue_by_month(conn),
            "revenue_by_category": sql_mod.revenue_by_category(conn),
            "revenue_by_state": sql_mod.revenue_by_state(conn),
            "payment_methods": sql_mod.payment_methods(conn),
            "customer_geography": sql_mod.customer_geography(conn),
        }
    return _cache["analytics"]


def load_cohort_matrix() -> tuple[pd.DataFrame, dict[str, float]]:
    """Load cohort retention matrix."""
    if "cohort" not in _cache:
        conn = get_connection()
        _cache["cohort"] = cohort_mod.build_cohort_matrix(conn)
    return _cache["cohort"]


def load_customer_segments() -> pd.DataFrame:
    """Load enriched customer segments table."""
    if "customer_segments" not in _cache:
        conn = get_connection()
        _cache["customer_segments"] = conn.execute(
            "SELECT * FROM customer_segments"
        ).fetchdf()
    return _cache["customer_segments"]


def _load_churn_artifact() -> dict[str, Any] | None:
    """Load persisted churn model bundle (model + feature_names)."""
    if "churn_artifact" not in _cache:
        if not MODEL_PATH.exists():
            _cache["churn_artifact"] = None
        else:
            raw = joblib.load(MODEL_PATH)
            if isinstance(raw, dict) and "model" in raw:
                _cache["churn_artifact"] = raw
            else:
                _cache["churn_artifact"] = {"model": raw, "feature_names": None}
    return _cache["churn_artifact"]


def load_churn_model() -> Any:
    """Load persisted LightGBM classifier."""
    artifact = _load_churn_artifact()
    return artifact["model"] if artifact else None


def load_churn_feature_names() -> list[str] | None:
    """Load feature names saved with the churn model."""
    artifact = _load_churn_artifact()
    if artifact:
        names = artifact.get("feature_names")
        return list(names) if names is not None else None
    return None


def load_master_orders() -> pd.DataFrame:
    """Load master orders for date filtering."""
    if "master_orders" not in _cache:
        conn = get_connection()
        _cache["master_orders"] = conn.execute(
            """
            SELECT
                order_id,
                customer_unique_id,
                customer_state,
                order_purchase_timestamp,
                order_value,
                payment_type
            FROM master_orders
            """
        ).fetchdf()
        _cache["master_orders"]["order_purchase_timestamp"] = pd.to_datetime(
            _cache["master_orders"]["order_purchase_timestamp"]
        )
    return _cache["master_orders"]


def customer_hash(customer_id: str) -> str:
    """Anonymize customer ID for display."""
    return hashlib.sha256(customer_id.encode()).hexdigest()[:12]

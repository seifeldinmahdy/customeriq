"""LightGBM churn prediction and model evaluation."""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb
import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    auc,
    classification_report,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

from pipeline import CHURN_INACTIVE_DAYS, MODELS_DIR, PLOTS_DIR, SNAPSHOT_DATE

logger = logging.getLogger(__name__)

SQL_CHURN_FEATURES = f"""
WITH customer_orders AS (
    SELECT
        m.customer_unique_id,
        DATE_DIFF(
            'day',
            MAX(CAST(m.order_purchase_timestamp AS DATE)),
            DATE '{SNAPSHOT_DATE}'
        ) AS recency_days,
        COUNT(DISTINCT m.order_id) AS frequency,
        SUM(m.order_value) AS total_monetary,
        AVG(m.order_value) AS avg_order_value,
        AVG(m.avg_review_score) AS avg_review_score,
        AVG(m.delivery_days) AS avg_delivery_days,
        AVG(
            CASE
                WHEN CAST(m.order_delivered_customer_date AS DATE)
                     > CAST(m.order_estimated_delivery_date AS DATE)
                THEN 1.0 ELSE 0.0
            END
        ) AS late_delivery_rate,
        MODE(m.payment_type) AS preferred_payment_type,
        MODE(m.customer_state) AS customer_state,
        DATE_DIFF(
            'day',
            MIN(CAST(m.order_purchase_timestamp AS DATE)),
            DATE '{SNAPSHOT_DATE}'
        ) AS days_since_first_order
    FROM master_orders m
    GROUP BY m.customer_unique_id
),
category_diversity AS (
    SELECT
        c.customer_unique_id,
        COUNT(DISTINCT p.product_category_name) AS item_diversity
    FROM master_orders mo
    JOIN customers c ON mo.customer_id = c.customer_id
    JOIN order_items oi ON mo.order_id = oi.order_id
    JOIN products p ON oi.product_id = p.product_id
    GROUP BY c.customer_unique_id
)
SELECT
    co.*,
    cd.item_diversity,
    CASE WHEN co.recency_days > {CHURN_INACTIVE_DAYS} THEN 1 ELSE 0 END AS is_churned
FROM customer_orders co
LEFT JOIN category_diversity cd ON co.customer_unique_id = cd.customer_unique_id
"""

SQL_UPDATE_SEGMENTS_CHURN = """
CREATE OR REPLACE TABLE customer_segments AS
SELECT
    s.*,
    c.churn_probability,
    c.is_churned_pred
FROM customer_segments s
LEFT JOIN churn_scores c ON s.customer_unique_id = c.customer_unique_id
"""

SQL_SEGMENT_CHURN_STATS = """
SELECT
    segment_name,
    cluster_id,
    COUNT(*) AS segment_size,
    AVG(is_churned) AS churn_rate,
    AVG(churn_probability) AS avg_churn_probability,
    SUM(monetary * churn_probability) AS revenue_at_risk
FROM customer_segments_enriched
GROUP BY segment_name, cluster_id
ORDER BY churn_rate DESC
"""


def build_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """One-hot payment types and target-encode state; return X, y, feature names."""
    work = df.copy()
    work["preferred_payment_type"] = work["preferred_payment_type"].fillna("unknown")
    work["customer_state"] = work["customer_state"].fillna("XX")

    payment_dummies = pd.get_dummies(work["preferred_payment_type"], prefix="pay")
    state_means = work.groupby("customer_state")["is_churned"].mean()
    work["state_churn_rate"] = work["customer_state"].map(state_means)

    # recency_days is excluded — it directly defines the churn label (inactive > 90 days)
    numeric_cols = [
        "frequency",
        "total_monetary",
        "avg_order_value",
        "avg_review_score",
        "avg_delivery_days",
        "late_delivery_rate",
        "days_since_first_order",
        "item_diversity",
        "state_churn_rate",
    ]
    for col in numeric_cols:
        work[col] = work[col].fillna(work[col].median())

    X = pd.concat([work[numeric_cols], payment_dummies], axis=1)
    y = work["is_churned"]
    return X, y, list(X.columns)


def train_churn_model(
    conn: duckdb.DuckDBPyConnection,
) -> tuple[lgb.LGBMClassifier, pd.DataFrame, dict[str, float], pd.DataFrame]:
    """
    Train LightGBM churn model, evaluate, save artifacts, update customer_segments.
    """
    logger.info("Building churn features (snapshot=%s, inactive>%s days)...", SNAPSHOT_DATE, CHURN_INACTIVE_DAYS)
    features = conn.execute(SQL_CHURN_FEATURES).fetchdf()
    logger.info(
        "Churn rate: %.2f%% (%s / %s customers)",
        100 * features["is_churned"].mean(),
        features["is_churned"].sum(),
        len(features),
    )

    X, y, feature_names = build_feature_matrix(features)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )

    model = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        class_weight="balanced",
        random_state=42,
        verbose=-1,
    )
    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "pr_auc": float(auc(*precision_recall_curve(y_test, y_prob)[1::-1])),
        "f1": float(f1_score(y_test, y_pred)),
    }
    logger.info("Test ROC-AUC: %.4f, PR-AUC: %.4f, F1: %.4f", metrics["roc_auc"], metrics["pr_auc"], metrics["f1"])
    print("\n--- Classification report ---")
    print(classification_report(y_test, y_pred, target_names=["active", "churned"]))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": model, "feature_names": feature_names},
        MODELS_DIR / "churn_model.pkl",
    )

    _save_evaluation_plots(model, X_test, y_test, y_prob, feature_names, PLOTS_DIR)

    full_prob = model.predict_proba(X)[:, 1]
    churn_scores = features[["customer_unique_id", "is_churned"]].copy()
    churn_scores["churn_probability"] = full_prob
    churn_scores["is_churned_pred"] = (full_prob >= 0.5).astype(int)

    segments = conn.execute("SELECT * FROM customer_segments").fetchdf()
    enriched = segments.merge(
        churn_scores[
            ["customer_unique_id", "is_churned", "churn_probability", "is_churned_pred"]
        ],
        on="customer_unique_id",
        how="left",
    )
    conn.register("customer_segments_enriched", enriched)
    conn.register("segments_with_churn", enriched)

    conn.execute(
        """
        CREATE OR REPLACE TABLE customer_segments AS
        SELECT * FROM segments_with_churn
        """
    )

    segment_stats = conn.execute(
        """
        SELECT
            segment_name,
            cluster_id,
            COUNT(*) AS segment_size,
            AVG(is_churned) AS churn_rate,
            AVG(churn_probability) AS avg_churn_probability,
            SUM(monetary * churn_probability) AS revenue_at_risk
        FROM customer_segments
        GROUP BY segment_name, cluster_id
        ORDER BY churn_rate DESC
        """
    ).fetchdf()

    print("\n--- Churn by segment ---")
    print(segment_stats.to_string(index=False))

    return model, segment_stats, metrics, enriched


def _save_evaluation_plots(
    model: lgb.LGBMClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_prob: np.ndarray,
    feature_names: list[str],
    plots_dir: Path,
) -> None:
    """Save feature importance, ROC, and PR curves."""
    plots_dir.mkdir(parents=True, exist_ok=True)

    imp = pd.DataFrame(
        {"feature": feature_names, "importance": model.feature_importances_},
    ).sort_values("importance", ascending=False).head(20)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=imp, y="feature", x="importance", ax=ax)
    ax.set_title("Top 20 Churn Feature Importances")
    fig.tight_layout()
    fig.savefig(plots_dir / "churn_feature_importance.png", dpi=120)
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"AUC={roc_auc_score(y_test, y_prob):.3f}")
    ax.plot([0, 1], [0, 1], "k--")
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.set_title("ROC Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "churn_roc_curve.png", dpi=120)
    plt.close(fig)

    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(rec, prec)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    fig.tight_layout()
    fig.savefig(plots_dir / "churn_pr_curve.png", dpi=120)
    plt.close(fig)

    logger.info("Churn evaluation plots saved")

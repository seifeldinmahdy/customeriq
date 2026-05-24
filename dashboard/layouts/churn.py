"""Churn intelligence dashboard tab."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Input, Output, callback, dcc, html, dash_table
import dash_bootstrap_components as dbc

from dashboard.data_store import customer_hash, load_customer_segments, load_segments
from pipeline import PLOTS_DIR


def _load_feature_importance() -> pd.DataFrame:
    """Load feature importance from saved LightGBM model."""
    from dashboard.data_store import load_churn_feature_names, load_churn_model

    model = load_churn_model()
    if model is not None and hasattr(model, "feature_importances_"):
        names = load_churn_feature_names()
        if not names:
            names = [f"feature_{i}" for i in range(len(model.feature_importances_))]
        return (
            pd.DataFrame({"feature": list(names), "importance": model.feature_importances_})
            .sort_values("importance", ascending=False)
        )

    segments = load_customer_segments()
    if segments.empty:
        return pd.DataFrame(columns=["feature", "importance"])
    corr = segments[["frequency", "monetary", "churn_probability"]].corr()["churn_probability"]
    return corr.drop("churn_probability").abs().sort_values(ascending=False).reset_index().rename(
        columns={"index": "feature", "churn_probability": "importance"}
    )


def layout() -> html.Div:
    """Return churn tab layout."""
    return html.Div(
        [
            html.H4("Churn Intelligence", className="mb-4"),
            dbc.Row(id="churn-kpis", className="mb-3"),
            dbc.Row(
                [
                    dbc.Col(dcc.Graph(id="churn-by-segment"), md=6),
                    dbc.Col(dcc.Graph(id="churn-feature-importance"), md=6),
                ]
            ),
            dbc.Row(
                dbc.Col(dcc.Graph(id="churn-probability-dist"), md=12),
                className="mt-3",
            ),
            dbc.Row(
                dbc.Col(
                    [
                        html.H5("Top 100 Highest-Risk Customers"),
                        dash_table.DataTable(
                            id="churn-risk-table",
                            page_size=10,
                            style_table={"overflowX": "auto"},
                            style_cell={"textAlign": "left", "padding": "8px"},
                            style_header={"fontWeight": "bold", "backgroundColor": "#f8f9fa"},
                        ),
                    ],
                    md=12,
                ),
                className="mt-3",
            ),
        ]
    )


def register_callbacks(app: Any) -> None:
    """Register churn tab callbacks."""

    @callback(
        Output("churn-kpis", "children"),
        Output("churn-by-segment", "figure"),
        Output("churn-feature-importance", "figure"),
        Output("churn-probability-dist", "figure"),
        Output("churn-risk-table", "data"),
        Output("churn-risk-table", "columns"),
        Input("tabs", "value"),
    )
    def update_churn(_tab: str) -> tuple[Any, ...]:
        """Update churn dashboard components."""
        segments = load_customer_segments()
        profiles = load_segments()

        if segments.empty:
            empty = go.Figure()
            return html.Div(), empty, empty, empty, [], []

        churn_rate = segments["is_churned"].mean()
        at_risk = (segments["churn_probability"] >= 0.5).sum()
        revenue_at_risk = (segments["monetary"] * segments["churn_probability"]).sum()

        kpis = dbc.Row(
            [
                dbc.Col(
                    dbc.Card(dbc.CardBody([
                        html.H6("Overall Churn Rate"),
                        html.H3(f"{churn_rate:.1%}"),
                    ])),
                    md=4,
                ),
                dbc.Col(
                    dbc.Card(dbc.CardBody([
                        html.H6("Customers at Risk"),
                        html.H3(f"{at_risk:,}"),
                    ])),
                    md=4,
                ),
                dbc.Col(
                    dbc.Card(dbc.CardBody([
                        html.H6("Revenue at Risk"),
                        html.H3(f"R$ {revenue_at_risk:,.0f}"),
                    ])),
                    md=4,
                ),
            ]
        )

        seg_churn = (
            segments.groupby("segment_name")
            .agg(churn_rate=("is_churned", "mean"), size=("customer_unique_id", "count"))
            .reset_index()
        )
        bar_fig = px.bar(
            seg_churn,
            x="segment_name",
            y="churn_rate",
            title="Churn Rate by Segment",
            labels={"churn_rate": "Churn Rate", "segment_name": "Segment"},
            color="segment_name",
        )
        bar_fig.update_layout(showlegend=False, margin=dict(t=40))

        imp_df = _load_feature_importance().head(15)
        imp_fig = px.bar(
            imp_df,
            x="importance",
            y="feature",
            orientation="h",
            title="Top Churn Drivers (correlation proxy)",
        )
        imp_fig.update_layout(margin=dict(t=40, l=100))

        hist_fig = px.histogram(
            segments,
            x="churn_probability",
            nbins=40,
            title="Churn Probability Distribution",
            labels={"churn_probability": "Churn Probability"},
        )
        hist_fig.update_layout(margin=dict(t=40))

        top_risk = (
            segments.nlargest(100, "churn_probability")[
                ["customer_unique_id", "segment_name", "monetary", "churn_probability"]
            ]
            .copy()
        )
        top_risk["customer_id"] = top_risk["customer_unique_id"].apply(customer_hash)
        top_risk = top_risk.drop(columns=["customer_unique_id"])
        top_risk["churn_probability"] = top_risk["churn_probability"].round(3)
        top_risk["monetary"] = top_risk["monetary"].round(2)

        columns = [{"name": c.replace("_", " ").title(), "id": c} for c in top_risk.columns]
        return kpis, bar_fig, imp_fig, hist_fig, top_risk.to_dict("records"), columns

"""Retention cohorts dashboard tab."""

from __future__ import annotations

from typing import Any

import plotly.express as px
import plotly.graph_objects as go
from dash import Input, Output, callback, dcc, html
import dash_bootstrap_components as dbc

from dashboard.data_store import load_cohort_matrix


def layout() -> html.Div:
    """Return cohorts tab layout."""
    return html.Div(
        [
            html.H4("Retention Cohorts", className="mb-4"),
            dbc.Row(id="cohort-summary-stats", className="mb-3"),
            dbc.Row(
                [
                    dbc.Col(dcc.Graph(id="cohort-heatmap"), md=8),
                    dbc.Col(dcc.Graph(id="cohort-retention-curve"), md=4),
                ]
            ),
        ]
    )


def register_callbacks(app: Any) -> None:
    """Register cohorts tab callbacks."""

    @callback(
        Output("cohort-summary-stats", "children"),
        Output("cohort-heatmap", "figure"),
        Output("cohort-retention-curve", "figure"),
        Input("tabs", "value"),
    )
    def update_cohorts(_tab: str) -> tuple[Any, ...]:
        """Update cohort visualizations."""
        matrix, summary = load_cohort_matrix()

        m1 = summary.get("month_1", 0)
        m3 = summary.get("month_3", 0)
        m6 = summary.get("month_6", 0)

        avg_by_period = matrix.mean(axis=0)
        best_period = int(avg_by_period.idxmax()) if len(avg_by_period) else 0
        worst_period = int(avg_by_period.idxmin()) if len(avg_by_period) else 0

        stats = dbc.Row(
            [
                dbc.Col(dbc.Alert(f"M1 Retention: {m1:.1%}", color="primary"), md=3),
                dbc.Col(dbc.Alert(f"M3 Retention: {m3:.1%}", color="info"), md=3),
                dbc.Col(dbc.Alert(f"Best period: Month {best_period}", color="success"), md=3),
                dbc.Col(dbc.Alert(f"Worst period: Month {worst_period}", color="warning"), md=3),
            ]
        )

        display = matrix.iloc[:, :13]
        heatmap = px.imshow(
            display.values,
            labels=dict(x="Period", y="Cohort", color="Retention"),
            x=[str(c) for c in display.columns],
            y=display.index.tolist(),
            aspect="auto",
            color_continuous_scale="Blues",
            title="Cohort Retention Heatmap",
        )
        heatmap.update_traces(
            hovertemplate="Cohort: %{y}<br>Period: %{x}<br>Retention: %{z:.1%}<extra></extra>"
        )
        heatmap.update_layout(margin=dict(t=40))

        curve_periods = [c for c in range(13) if c in matrix.columns]
        curve = matrix[curve_periods].mean(axis=0)
        curve_fig = go.Figure()
        curve_fig.add_trace(
            go.Scatter(
                x=curve_periods,
                y=curve.values,
                mode="lines+markers",
                name="Avg retention",
            )
        )
        curve_fig.update_layout(
            title="Average Retention Curve",
            xaxis_title="Months since first order",
            yaxis_title="Retention rate",
            yaxis_tickformat=".0%",
            margin=dict(t=40),
        )

        return stats, heatmap, curve_fig

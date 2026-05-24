"""Customer segments dashboard tab."""

from __future__ import annotations

from typing import Any

import plotly.express as px
import plotly.graph_objects as go
from dash import Input, Output, callback, dcc, html
import dash_bootstrap_components as dbc

from dashboard.data_store import load_customer_segments, load_segments

SEGMENT_COLORS = px.colors.qualitative.Set2


def layout() -> html.Div:
    """Return segments tab layout."""
    profiles = load_segments()
    options = [
        {"label": p["segment_name"], "value": p["cluster_id"]}
        for p in profiles
    ] or [{"label": "No segments", "value": 0}]

    return html.Div(
        [
            html.H4("Customer Segments", className="mb-4"),
            dbc.Row(
                [
                    dbc.Col(dcc.Graph(id="segments-size-chart"), md=6),
                    dbc.Col(
                        [
                            html.Label("Select segment"),
                            dcc.Dropdown(
                                id="segment-selector",
                                options=options,
                                value=options[0]["value"] if options else 0,
                                clearable=False,
                            ),
                            dcc.Graph(id="segments-radar"),
                        ],
                        md=6,
                    ),
                ]
            ),
            dbc.Row(
                dbc.Col(dcc.Graph(id="segments-scatter"), md=12),
                className="mt-3",
            ),
            dbc.Row(
                dbc.Col(html.Div(id="segment-profile-card"), md=12),
                className="mt-3",
            ),
        ]
    )


def register_callbacks(app: Any) -> None:
    """Register segments tab callbacks."""

    @callback(
        Output("segments-size-chart", "figure"),
        Output("segments-scatter", "figure"),
        Output("segments-radar", "figure"),
        Output("segment-profile-card", "children"),
        Input("segment-selector", "value"),
    )
    def update_segments(selected_cluster: int) -> tuple[Any, ...]:
        """Update segment visualizations and profile card."""
        profiles = load_segments()
        segments = load_customer_segments()

        if segments.empty or not profiles:
            empty = go.Figure()
            return empty, empty, empty, html.P("Run pipeline to generate segments.")

        size_df = segments.groupby("segment_name").size().reset_index(name="count")
        bar_fig = px.bar(
            size_df,
            x="segment_name",
            y="count",
            color="segment_name",
            title="Segment Sizes",
            color_discrete_sequence=SEGMENT_COLORS,
        )
        bar_fig.update_layout(showlegend=False, margin=dict(t=40))

        scatter = px.scatter(
            segments,
            x="recency_days",
            y="monetary",
            size="frequency",
            color="segment_name",
            hover_data=["customer_unique_id"],
            title="Recency vs Monetary (size = frequency)",
            size_max=18,
            color_discrete_sequence=SEGMENT_COLORS,
        )
        scatter.update_layout(margin=dict(t=40))

        profile = next((p for p in profiles if p["cluster_id"] == selected_cluster), profiles[0])
        radar_fig = go.Figure()
        radar_fig.add_trace(
            go.Scatterpolar(
                r=[
                    profile.get("mean_recency_score", 3),
                    profile.get("mean_frequency_score", 3),
                    profile.get("mean_monetary_score", 3),
                ],
                theta=["Recency", "Frequency", "Monetary"],
                fill="toself",
                name=profile["segment_name"],
            )
        )
        radar_fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 5.5])),
            title=f"RFM Radar — {profile['segment_name']}",
            margin=dict(t=50),
        )

        churn_pct = profile.get("churn_rate", 0) * 100
        card = dbc.Card(
            [
                dbc.CardHeader(html.H5(profile["segment_name"])),
                dbc.CardBody(
                    [
                        dbc.Row(
                            [
                                dbc.Col(html.P(f"Size: {profile['size']:,} customers")),
                                dbc.Col(html.P(f"Avg spend: R$ {profile.get('avg_monetary', 0):,.2f}")),
                                dbc.Col(html.P(f"Churn risk: {churn_pct:.1f}%")),
                            ]
                        ),
                        html.Hr(),
                        html.P(profile.get("description", ""), className="lead"),
                        html.H6("Recommendations"),
                        html.Ul(
                            [html.Li(r) for r in profile.get("recommendations", [])]
                        ),
                    ]
                ),
            ],
            className="shadow-sm",
        )

        return bar_fig, scatter, radar_fig, card

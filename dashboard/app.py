"""Plotly Dash application entrypoint."""

from __future__ import annotations

import logging

import dash
import dash_bootstrap_components as dbc
from dash import Input, Output, callback, dcc, html

from dashboard.layouts import cohorts, churn, overview, segments

logger = logging.getLogger(__name__)

TAB_OVERVIEW = "tab-overview"
TAB_SEGMENTS = "tab-segments"
TAB_CHURN = "tab-churn"
TAB_COHORTS = "tab-cohorts"


def create_app() -> dash.Dash:
    """Create and configure the Dash application."""
    app = dash.Dash(
        __name__,
        external_stylesheets=[dbc.themes.FLATLY],
        suppress_callback_exceptions=True,
        title="CustomerIQ",
    )

    app.layout = dbc.Container(
        [
            dbc.Navbar(
                dbc.Container(
                    [
                        dbc.NavbarBrand("CustomerIQ", className="fw-bold"),
                        html.Span(
                            "Customer Segmentation & Churn Intelligence",
                            className="text-muted ms-2 d-none d-md-inline",
                        ),
                    ],
                    fluid=True,
                ),
                color="dark",
                dark=True,
                className="mb-4",
            ),
            dcc.Tabs(
                id="tabs",
                value=TAB_OVERVIEW,
                children=[
                    dcc.Tab(label="Business Overview", value=TAB_OVERVIEW),
                    dcc.Tab(label="Customer Segments", value=TAB_SEGMENTS),
                    dcc.Tab(label="Churn Intelligence", value=TAB_CHURN),
                    dcc.Tab(label="Retention Cohorts", value=TAB_COHORTS),
                ],
                className="mb-4",
            ),
            html.Div(id="tab-content"),
        ],
        fluid=True,
    )

    @callback(Output("tab-content", "children"), Input("tabs", "value"))
    def render_tab(tab: str) -> html.Div:
        """Render the active tab layout."""
        if tab == TAB_SEGMENTS:
            return segments.layout()
        if tab == TAB_CHURN:
            return churn.layout()
        if tab == TAB_COHORTS:
            return cohorts.layout()
        return overview.layout()

    overview.register_callbacks(app)
    segments.register_callbacks(app)
    churn.register_callbacks(app)
    cohorts.register_callbacks(app)

    return app


def run_dashboard(host: str = "127.0.0.1", port: int = 8050, debug: bool = False) -> None:
    """Launch the Dash server."""
    app = create_app()
    logger.info("Starting dashboard at http://%s:%s", host, port)
    app.run(host=host, port=port, debug=debug)

"""Business overview dashboard tab."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Input, Output, callback, dcc, html
import dash_bootstrap_components as dbc

from dashboard.data_store import load_analytics, load_master_orders

# Brazil state codes for choropleth
STATE_NAMES = {
    "AC": "Acre", "AL": "Alagoas", "AP": "Amapá", "AM": "Amazonas",
    "BA": "Bahia", "CE": "Ceará", "DF": "Distrito Federal", "ES": "Espírito Santo",
    "GO": "Goiás", "MA": "Maranhão", "MT": "Mato Grosso", "MS": "Mato Grosso do Sul",
    "MG": "Minas Gerais", "PA": "Pará", "PB": "Paraíba", "PR": "Paraná",
    "PE": "Pernambuco", "PI": "Piauí", "RJ": "Rio de Janeiro", "RN": "Rio Grande do Norte",
    "RS": "Rio Grande do Sul", "RO": "Rondônia", "RR": "Roraima", "SC": "Santa Catarina",
    "SP": "São Paulo", "SE": "Sergipe", "TO": "Tocantins",
}


def _kpi_card(title: str, value: str, color: str = "primary") -> dbc.Card:
    """Build a KPI card component."""
    return dbc.Card(
        dbc.CardBody([html.H6(title, className="text-muted"), html.H3(value)]),
        className=f"border-{color} mb-3",
    )


def layout() -> html.Div:
    """Return overview tab layout."""
    orders = load_master_orders()
    min_date = orders["order_purchase_timestamp"].min().date()
    max_date = orders["order_purchase_timestamp"].max().date()

    return html.Div(
        [
            html.H4("Business Overview", className="mb-4"),
            dcc.RangeSlider(
                id="overview-date-range",
                min=0,
                max=(max_date - min_date).days,
                value=[0, (max_date - min_date).days],
                marks={
                    0: str(min_date),
                    (max_date - min_date).days: str(max_date),
                },
                step=1,
                tooltip={"placement": "bottom"},
            ),
            dbc.Row(id="overview-kpis", className="mt-4"),
            dbc.Row(
                [
                    dbc.Col(dcc.Graph(id="overview-revenue-trend"), md=8),
                    dbc.Col(dcc.Graph(id="overview-categories"), md=4),
                ],
                className="mt-3",
            ),
            dbc.Row(
                [
                    dbc.Col(dcc.Graph(id="overview-choropleth"), md=7),
                    dbc.Col(dcc.Graph(id="overview-payments"), md=5),
                ],
                className="mt-3",
            ),
        ]
    )


def register_callbacks(app: Any) -> None:
    """Register overview tab callbacks."""

    @callback(
        Output("overview-kpis", "children"),
        Output("overview-revenue-trend", "figure"),
        Output("overview-categories", "figure"),
        Output("overview-choropleth", "figure"),
        Output("overview-payments", "figure"),
        Input("overview-date-range", "value"),
    )
    def update_overview(date_range: list[int]) -> tuple[Any, ...]:
        """Update all overview charts based on date filter."""
        orders = load_master_orders()
        analytics = load_analytics()
        min_date = orders["order_purchase_timestamp"].min()
        start = min_date + pd.Timedelta(days=date_range[0])
        end = min_date + pd.Timedelta(days=date_range[1])

        filtered = orders[
            (orders["order_purchase_timestamp"] >= start)
            & (orders["order_purchase_timestamp"] <= end)
        ]

        total_revenue = filtered["order_value"].sum()
        total_orders = filtered["order_id"].nunique()
        total_customers = filtered["customer_unique_id"].nunique()
        aov = total_revenue / total_orders if total_orders else 0

        kpis = dbc.Row(
            [
                dbc.Col(_kpi_card("Total Revenue", f"R$ {total_revenue:,.0f}"), md=3),
                dbc.Col(_kpi_card("Total Orders", f"{total_orders:,}", "success"), md=3),
                dbc.Col(_kpi_card("Total Customers", f"{total_customers:,}", "info"), md=3),
                dbc.Col(_kpi_card("Avg Order Value", f"R$ {aov:,.2f}", "warning"), md=3),
            ]
        )

        monthly = (
            filtered.assign(month=filtered["order_purchase_timestamp"].dt.to_period("M").dt.to_timestamp())
            .groupby("month")
            .agg(gmv=("order_value", "sum"), orders=("order_id", "nunique"))
            .reset_index()
        )
        trend_fig = go.Figure()
        trend_fig.add_trace(
            go.Scatter(x=monthly["month"], y=monthly["gmv"], name="GMV", line=dict(color="#636EFA"))
        )
        trend_fig.add_trace(
            go.Bar(x=monthly["month"], y=monthly["orders"], name="Orders", yaxis="y2", opacity=0.4)
        )
        trend_fig.update_layout(
            title="Monthly Revenue & Orders",
            yaxis=dict(title="GMV (BRL)"),
            yaxis2=dict(title="Orders", overlaying="y", side="right"),
            legend=dict(orientation="h"),
            margin=dict(t=40),
        )

        cat_df = analytics["revenue_by_category"].head(10)
        cat_fig = px.bar(
            cat_df,
            x="revenue",
            y="category",
            orientation="h",
            title="Top 10 Categories",
            labels={"revenue": "Revenue (BRL)", "category": ""},
        )
        cat_fig.update_layout(margin=dict(t=40, l=120))

        state_df = (
            filtered.groupby("customer_state")
            .agg(gmv=("order_value", "sum"))
            .reset_index()
        )
        try:
            import json
            import urllib.request

            geo_url = (
                "https://raw.githubusercontent.com/Anuj579/data/master/brazil-states.geojson"
            )
            with urllib.request.urlopen(geo_url, timeout=5) as resp:
                brazil_geo = json.load(resp)
            choropleth = px.choropleth(
                state_df,
                geojson=brazil_geo,
                locations="customer_state",
                featureidkey="id",
                color="gmv",
                title="Revenue by State (Brazil)",
                color_continuous_scale="Blues",
                labels={"gmv": "GMV (BRL)"},
            )
            choropleth.update_geos(fitbounds="locations", visible=False)
            choropleth.update_layout(margin=dict(t=40))
        except Exception:
            state_sorted = state_df.sort_values("gmv", ascending=True).tail(20)
            choropleth = px.bar(
                state_sorted,
                x="gmv",
                y="customer_state",
                orientation="h",
                title="Revenue by State (Brazil)",
                labels={"gmv": "GMV (BRL)", "customer_state": "State"},
                color="gmv",
                color_continuous_scale="Blues",
            )
            choropleth.update_layout(margin=dict(t=40, l=60))

        pay = analytics["payment_methods"]
        pay_fig = px.pie(
            pay,
            names="payment_type",
            values="total_value",
            hole=0.45,
            title="Payment Methods",
        )
        pay_fig.update_layout(margin=dict(t=40))

        return kpis, trend_fig, cat_fig, choropleth, pay_fig

"""Plotly figure builders for the Streamlit dashboard, styled to match the
RAH dashboard's dark theme (``plotly_dark`` template, navy backgrounds,
accent-blue primary series). Presentation-only: reads the same data the
backend (``xva_engine.curve_builder`` etc.) already produces, no financial
logic lives here.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from xva_engine.curve_builder import ZeroCurve, zero_rate
from utils import ACCENT, BG, GRID, MUTED, MUTED_2, ORANGE, RED, YELLOW

_LAYOUT_DEFAULTS = dict(
    template="plotly_dark",
    paper_bgcolor=BG,
    plot_bgcolor=BG,
    font=dict(color=MUTED),
    height=320,
    margin=dict(l=0, r=0, t=8, b=0),
)


def _dark_layout(fig: go.Figure, **overrides) -> go.Figure:
    layout = {**_LAYOUT_DEFAULTS, **overrides}
    fig.update_layout(**layout)
    return fig


def plotly_curve_chart(curve: ZeroCurve) -> go.Figure:
    t_max = float(curve.tenors[-1]) * 1.1
    grid = np.linspace(0.01, t_max, 200)
    rates_pct = [zero_rate(curve, float(t)) * 100 for t in grid]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=grid, y=rates_pct, mode="lines", name="Zero curve", line=dict(color=ACCENT, width=2.5)))
    fig.add_trace(
        go.Scatter(
            x=curve.tenors,
            y=curve.zero_rates * 100,
            mode="markers",
            name="Bootstrapped nodes",
            marker=dict(color=ORANGE, size=7),
        )
    )
    return _dark_layout(
        fig,
        xaxis=dict(title="Maturity (yrs)", showgrid=False, zeroline=False),
        yaxis=dict(title="Zero rate (%)", showgrid=True, gridcolor=GRID, zeroline=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )


def plotly_exposure_chart(
    time_grid: np.ndarray,
    expected_exposure: np.ndarray,
    expected_negative_exposure: np.ndarray | None = None,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=time_grid,
            y=expected_exposure,
            mode="lines",
            name="Expected Exposure EE(t)",
            line=dict(color=ACCENT, width=2.5),
            fill="tozeroy",
            fillcolor="rgba(59,130,246,0.12)",
        )
    )
    if expected_negative_exposure is not None:
        fig.add_trace(
            go.Scatter(
                x=time_grid,
                y=expected_negative_exposure,
                mode="lines",
                name="Expected Negative Exposure ENE(t)",
                line=dict(color=RED, width=2.5),
                fill="tozeroy",
                fillcolor="rgba(239,68,68,0.12)",
            )
        )
    return _dark_layout(
        fig,
        xaxis=dict(title="Time (yrs)", showgrid=False, zeroline=False),
        yaxis=dict(title="Exposure", showgrid=True, gridcolor=GRID, zeroline=True, zerolinecolor=GRID),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )


def plotly_xva_components_chart(cva: float, dva: float, fva: float, mva: float, kva: float) -> go.Figure:
    labels = ["CVA", "DVA", "FVA", "MVA", "KVA"]
    values = [cva, dva, fva, mva, kva]
    colors = [RED, ACCENT, ORANGE, YELLOW, MUTED_2]

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=colors,
            text=[f"{v:,.2f}" for v in values],
            textposition="outside",
        )
    )
    return _dark_layout(
        fig,
        xaxis=dict(showgrid=False, zeroline=False),
        yaxis=dict(title="Value", showgrid=True, gridcolor=GRID, zeroline=False),
        showlegend=False,
    )


def plotly_valuation_bar_chart(market_price: float, model_price: float, fair_value_with_cva: float) -> go.Figure:
    labels = ["Market Price", "Fair Value (no CVA)", "Fair Value (with CVA)"]
    values = [market_price, model_price, fair_value_with_cva]
    colors = [MUTED_2, ACCENT, ORANGE]

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=colors,
            text=[f"{v:,.2f}" for v in values],
            textposition="outside",
        )
    )
    return _dark_layout(
        fig,
        xaxis=dict(showgrid=False, zeroline=False),
        yaxis=dict(title="Price", showgrid=True, gridcolor=GRID, zeroline=False),
        showlegend=False,
    )

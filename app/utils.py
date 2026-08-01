"""Shared helpers for the Streamlit front-end: session-state defaults,
formatting, a rating-to-spread lookup, CSS injection, and a small adapter
for turning an uploaded CSV into something ``data_interface.load_curve_from_csv``
can read (no curve-parsing logic is duplicated here).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

# Indicative CDS-equivalent spreads by rating bucket, used only as a UI
# convenience when the user picks "rating" instead of typing a spread
# directly. Not sourced from live data; purely illustrative.
RATING_TO_SPREAD: dict[str, float] = {
    "AAA": 0.0025,
    "AA": 0.0040,
    "A": 0.0070,
    "BBB": 0.0130,
    "BB": 0.0280,
    "B": 0.0450,
    "CCC or below": 0.0800,
}

_SESSION_DEFAULTS = {
    "issuer": "",
    "bond_spec": None,
    "market_price": None,
    "credit_inputs": None,
    "bond_validated": False,
    "curve_source": "Risk-free curve (Treasuries/Bunds)",
    "par_yields": None,
    "zero_curve": None,
    "model_choice": "Hull-White-style",
    "hw_a": 0.10,
    "hw_sigma": 0.01,
    "n_paths": 5000,
    "time_step_choice": "Quarterly",
    "simulation_done": False,
    "time_grid": None,
    "expected_exposure": None,
    "survival_curve": None,
    "cva_total": None,
    "cva_legs": None,
    "model_price": None,
    "fair_value_with_cva": None,
    "duration": None,
    "convexity": None,
    "mispricing_result": None,
    "strategy_text": None,
}


def init_session_state() -> None:
    """Populate any missing session-state keys with their defaults. Safe to
    call at the top of every page; never overwrites an existing value."""
    for key, default in _SESSION_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = default


def inject_css() -> None:
    """A light CSS pass for a denser, more 'risk-report' feel than
    Streamlit's consumer-app default spacing."""
    st.markdown(
        """
        <style>
        .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1100px; }
        h1, h2, h3 { font-weight: 600; }
        [data-testid="stMetricValue"] { font-size: 1.4rem; }
        [data-testid="stSidebarNav"] li div a { font-size: 0.95rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_money(value: float | None, decimals: int = 4) -> str:
    if value is None:
        return "—"
    return f"{value:,.{decimals}f}"


def format_pct(value: float | None, decimals: int = 2, signed: bool = False) -> str:
    if value is None:
        return "—"
    sign = "+" if signed else ""
    return f"{value:{sign}.{decimals}%}"


def save_uploaded_csv_to_tempfile(uploaded_file) -> Path:
    """Write an ``st.file_uploader`` result to a temp file so it can be
    passed straight into ``data_interface.load_curve_from_csv`` unchanged."""
    tmp = tempfile.NamedTemporaryFile(mode="wb", suffix=".csv", delete=False)
    tmp.write(uploaded_file.getvalue())
    tmp.close()
    return Path(tmp.name)


def require_steps(*flags_and_labels: tuple[bool, str]) -> bool:
    """Show an error for each incomplete prerequisite step; return True if
    every step is complete. Pages call this before running/showing results
    that depend on earlier panels."""
    all_ok = True
    for flag, label in flags_and_labels:
        if not flag:
            st.error(f"Please complete '{label}' first.")
            all_ok = False
    return all_ok

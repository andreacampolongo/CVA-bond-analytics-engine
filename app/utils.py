"""Shared helpers for the Streamlit front-end: session-state defaults,
formatting, a rating-to-spread lookup, the RAH-style dark theme CSS, KPI/
status-pill HTML components, and a small adapter for turning an uploaded
CSV into something ``data_interface.load_curve_from_csv`` can read (no
curve-parsing logic is duplicated here).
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

# Palette ported from the RAH dashboard (Portfolio Construction_Project/app.py).
BG = "#050814"
CARD_BG = "#080d1a"
CARD_BG_ALT = "#0a0f1e"
TAG_BG = "#0f1829"
BORDER = "#111827"
BORDER_ALT = "#1F2937"
BORDER_TAG = "#2D3748"
GRID = "#0d1424"
TEXT = "#E5E7EB"
MUTED = "#9CA3AF"
MUTED_2 = "#6B7280"
MUTED_3 = "#4B5563"
ACCENT = "#3B82F6"
GREEN = "#4ADE80"
YELLOW = "#FACC15"
ORANGE = "#F97316"
RED = "#EF4444"

_SESSION_DEFAULTS = {
    "issuer": "",
    "bond_spec": None,
    "market_price": None,
    "credit_inputs": None,
    "own_credit_inputs": None,
    "bond_validated": False,
    "curve_source": "Risk-free curve (Treasuries/Bunds)",
    "par_yields": None,
    "zero_curve": None,
    "model_choice": "Hull-White-style",
    "hw_a": 0.10,
    "hw_sigma": 0.01,
    "n_paths": 5000,
    "time_step_choice": "Quarterly",
    "funding_spread": 0.005,
    "capital_hurdle_rate": 0.08,
    "im_multiplier": 0.10,
    "capital_ratio": 0.08,
    "simulation_done": False,
    "xva_result": None,
    "model_price": None,
    "fair_value_with_xva": None,
    "duration": None,
    "convexity": None,
    "mispricing_result": None,
    "strategy_text": None,
}


def init_session_state() -> None:
    """Populate any missing session-state keys with their defaults. Safe to
    call every rerun; never overwrites an existing value."""
    for key, default in _SESSION_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = default


def reset_session_state() -> None:
    """Clear all engine state back to defaults (the top-bar Reset button)."""
    for key, default in _SESSION_DEFAULTS.items():
        st.session_state[key] = default


def inject_css() -> None:
    """RAH-style dark dashboard CSS: hide the sidebar/default header, style
    native ``st.tabs()`` into a top nav bar, and define the KPI-card /
    status-pill components used across the dashboard."""
    st.markdown(
        f"""
        <style>
        [data-testid="collapsedControl"], section[data-testid="stSidebar"],
        header[data-testid="stHeader"] {{ display:none !important; }}
        .stApp {{ background:{BG}; color:{TEXT}; }}
        .block-container {{ padding-top:0.5rem !important; max-width:1200px !important; }}

        /* ── top bar ── */
        .cva-topbar {{ display:flex; align-items:center; gap:14px; padding:6px 4px 4px; }}
        .cva-wordmark {{ color:{ACCENT}; font-weight:800; font-size:22px; letter-spacing:.04em; }}
        .cva-tagline {{ color:{MUTED_2}; font-size:12px; }}

        /* ── native st.tabs() restyled as the nav bar ── */
        div[data-testid="stTabs"] {{ margin-top:0; }}
        div[data-testid="stTabs"] [role="tablist"] {{ border-bottom:1px solid {BORDER}; gap:0; }}
        [data-testid="stTab"] {{
            font-size:13px; font-weight:500; color:{MUTED_2} !important;
            border-bottom:2px solid transparent !important;
            padding:0 18px; height:44px;
            background:transparent; border-radius:0;
            transition:color .15s;
        }}
        [data-testid="stTab"] p {{ color:inherit !important; font-size:13px; font-weight:inherit; }}
        [data-testid="stTab"]:hover {{ color:#D1D5DB !important; }}
        [data-testid="stTab"][aria-selected="true"] {{
            color:{TEXT} !important;
            border-bottom:2px solid {ACCENT} !important;
            font-weight:600;
        }}
        div[data-testid="stTabPanel"] {{ padding-top:20px; }}

        /* ── KPI cards ── */
        .kpi-row {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:10px; margin-bottom:14px; }}
        .kpi-card {{ background:{CARD_BG}; border:1px solid {BORDER}; border-radius:10px; padding:16px 18px; }}
        .kpi-lbl {{ color:{MUTED_3}; font-size:10px; letter-spacing:.09em; text-transform:uppercase; margin-bottom:5px; }}
        .kpi-val {{ font-size:22px; font-weight:700; line-height:1.1; }}
        .kpi-sub {{ color:{MUTED_2}; font-size:11px; margin-top:4px; }}

        /* ── status pill ── */
        .status-pill {{ display:inline-block; padding:4px 12px; border-radius:20px; font-size:12px; font-weight:600; letter-spacing:.03em; }}

        /* ── generic card / section ── */
        .cva-card {{ background:{CARD_BG}; border:1px solid {BORDER}; border-radius:10px; padding:18px 22px; }}

        h1, h2, h3 {{ font-weight:600; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def kpi_html(label: str, value: str, color: str = TEXT, sub: str | None = None) -> str:
    """One KPI tile, matching RAH's ``.kpi-card`` component."""
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    return (
        f'<div class="kpi-card"><div class="kpi-lbl">{label}</div>'
        f'<div class="kpi-val" style="color:{color};">{value}</div>{sub_html}</div>'
    )


def status_pill_html(text: str, color: str) -> str:
    """A colored status badge, e.g. for the mispricing classification."""
    return f'<span class="status-pill" style="background:{color}22;color:{color};">{text}</span>'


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
    every step is complete."""
    all_ok = True
    for flag, label in flags_and_labels:
        if not flag:
            st.error(f"Complete the **{label}** tab above first.")
            all_ok = False
    return all_ok

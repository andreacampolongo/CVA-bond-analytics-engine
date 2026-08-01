import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st
from utils import RATING_TO_SPREAD, init_session_state, inject_css

from cva_engine.data_interface import BondSpec, CreditInputs, validate_bond_spec

st.set_page_config(page_title="Bond Input | CVA Engine", layout="wide")
init_session_state()
inject_css()

st.title("Bond Input")
st.caption("Enter the bond's characteristics, then validate before moving on.")

FREQ_MAP = {"Annual": 1, "Semiannual": 2, "Quarterly": 4}

col1, col2 = st.columns(2)
with col1:
    issuer = st.text_input("Issuer", value=st.session_state.issuer, placeholder="e.g. Oracle Corporation")
    coupon_pct = st.number_input("Coupon rate (%)", min_value=0.0, max_value=25.0, value=4.50, step=0.05)
    maturity_date = st.date_input("Maturity date", value=date.today() + timedelta(days=365 * 10))
    freq_label = st.selectbox("Payment frequency", list(FREQ_MAP.keys()), index=1)

with col2:
    face_value = st.number_input("Face value", min_value=0.01, value=100.0, step=1.0)
    market_price = st.number_input("Market price", min_value=0.01, value=94.5, step=0.1)
    spread_mode = st.radio("Credit spread or rating", ["Spread (bps)", "Rating"], horizontal=True)
    if spread_mode == "Spread (bps)":
        spread_bps = st.number_input("Credit spread (bps)", min_value=0.0, value=150.0, step=5.0)
        spread = spread_bps / 10_000
    else:
        rating = st.selectbox("Rating", list(RATING_TO_SPREAD.keys()), index=3)
        spread = RATING_TO_SPREAD[rating]
        st.caption(f"Indicative spread for {rating}: {spread * 10_000:.0f} bps (illustrative, not live market data)")

with st.expander("Advanced settings"):
    valuation_date = st.date_input("Pricing / valuation date", value=date.today())
    recovery_rate = st.number_input("Recovery rate (LGD assumption)", min_value=0.0, max_value=0.95, value=0.40, step=0.05)
    day_count = st.selectbox("Day count convention", ["ACT/365", "30/360"])

st.divider()

if st.button("Validate Bond", type="primary"):
    bond_spec = BondSpec(
        face_value=face_value,
        coupon_rate=coupon_pct / 100,
        coupon_freq=FREQ_MAP[freq_label],
        issue_date=valuation_date,
        maturity_date=maturity_date,
        day_count=day_count,
    )
    try:
        validate_bond_spec(bond_spec)
    except ValueError as exc:
        st.error(f"Bond validation failed: {exc}")
    else:
        st.session_state.issuer = issuer
        st.session_state.bond_spec = bond_spec
        st.session_state.market_price = market_price
        st.session_state.credit_inputs = CreditInputs(recovery_rate=recovery_rate, flat_spread=spread)
        st.session_state.bond_validated = True
        st.session_state.simulation_done = False  # inputs changed: invalidate stale results
        st.success(
            f"Bond is valid: {issuer or 'unnamed issuer'}, {coupon_pct:.2f}% coupon "
            f"({freq_label.lower()}), maturing {maturity_date.isoformat()}."
        )

if st.session_state.bond_validated:
    st.page_link("pages/2_Benchmark_Curve.py", label="Next: Benchmark Curve →")

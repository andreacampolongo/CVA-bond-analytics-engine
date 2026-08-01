import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from utils import format_money, format_pct, init_session_state, inject_css, require_steps

from cva_engine.curve_builder import discount_factor, zero_rate
from cva_engine.mispricing_engine import BUY, SELL_OR_HEDGE
from cva_engine.reporting import generate_report, plot_curve, plot_exposure_profile, plot_valuation_comparison

st.set_page_config(page_title="Results Dashboard | CVA Engine", layout="wide")
init_session_state()
inject_css()

st.title("Results Dashboard")

if not require_steps((st.session_state.simulation_done, "Simulation Settings")):
    st.page_link("pages/1_Bond_Input.py", label="← Back to Bond Input")
    st.page_link("pages/2_Benchmark_Curve.py", label="← Back to Benchmark Curve")
    st.page_link("pages/3_Simulation_Settings.py", label="← Back to Simulation Settings")
    st.stop()

bond = st.session_state.bond_spec
curve = st.session_state.zero_curve
market_price = st.session_state.market_price
model_price = st.session_state.model_price
fv_with_cva = st.session_state.fair_value_with_cva
cva_total = st.session_state.cva_total
mispricing = st.session_state.mispricing_result
time_grid = st.session_state.time_grid
ee = st.session_state.expected_exposure
cva_legs = st.session_state.cva_legs

issuer_label = st.session_state.issuer or "unnamed issuer"
st.caption(f"{issuer_label} — {bond.coupon_rate:.2%} coupon, maturing {bond.maturity_date.isoformat()}")

# --- A) Curve comparison ---
st.header("A. Curve Comparison")
st.caption(
    "Only the risk-free/custom curve selected in the Benchmark Curve panel is shown; "
    "an issuer-specific curve is not available in this version (no live data source)."
)
ax = plot_curve(curve)
st.pyplot(ax.figure)
plt.close(ax.figure)
curve_df = pd.DataFrame(
    {
        "Tenor (yrs)": curve.tenors,
        "Zero rate (%)": [zero_rate(curve, float(t)) * 100 for t in curve.tenors],
        "Discount factor": [discount_factor(curve, float(t)) for t in curve.tenors],
    }
)
st.dataframe(curve_df, hide_index=True, width="stretch")

# --- B) Bond valuation ---
st.header("B. Bond Valuation")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Fair value (no CVA)", format_money(model_price, 2))
c2.metric("Fair value (with CVA)", format_money(fv_with_cva, 2))
c3.metric("Market price", format_money(market_price, 2))
c4.metric("Mispricing gap", format_money(mispricing.gap, 2), delta=format_pct(mispricing.gap_pct, 2, signed=True))

ax = plot_valuation_comparison(market_price, model_price, fv_with_cva)
st.pyplot(ax.figure)
plt.close(ax.figure)

d1, d2 = st.columns(2)
d1.metric("Modified duration", format_money(st.session_state.duration, 2))
d2.metric("Convexity", format_money(st.session_state.convexity, 2))

# --- C) Exposure profile ---
st.header("C. Exposure Profile")
ax = plot_exposure_profile(time_grid, ee)
st.pyplot(ax.figure)
plt.close(ax.figure)
exposure_df = pd.DataFrame({"Time (yrs)": time_grid, "Expected exposure": ee})
st.dataframe(exposure_df, hide_index=True, width="stretch", height=250)

# --- D) CVA breakdown ---
st.header("D. CVA Breakdown")
legs_df = pd.DataFrame(
    [
        {
            "t_start": leg.t_start,
            "t_end": leg.t_end,
            "EE(t)": leg.expected_exposure,
            "ΔPD(t)": leg.default_prob,
            "DF(t)": leg.discount_factor,
            "LGD": leg.lgd,
            "Contribution": leg.contribution,
        }
        for leg in cva_legs
    ]
)
st.dataframe(legs_df, hide_index=True, width="stretch", height=250)
st.metric("Total CVA", format_money(cva_total, 4))

# --- E) Strategy suggestion ---
st.header("E. Strategy Suggestion")
if mispricing.signal == BUY:
    st.success("Classification: **Undervalued**")
elif mispricing.signal == SELL_OR_HEDGE:
    st.error("Classification: **Overvalued**")
else:
    st.info("Classification: **Fairly valued**")
st.write(st.session_state.strategy_text)

with st.expander("Full risk report (text)"):
    st.code(
        generate_report(
            bond,
            market_price,
            model_price,
            cva_total,
            mispricing,
            st.session_state.strategy_text,
            st.session_state.duration,
            st.session_state.convexity,
        ),
        language=None,
    )

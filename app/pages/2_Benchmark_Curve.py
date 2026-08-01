import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from utils import init_session_state, inject_css, require_steps, save_uploaded_csv_to_tempfile

from cva_engine.curve_builder import bootstrap_zero_curve, discount_factor, zero_rate
from cva_engine.data_interface import load_curve_from_csv
from cva_engine.reporting import plot_curve

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

st.set_page_config(page_title="Benchmark Curve | CVA Engine", layout="wide")
init_session_state()
inject_css()

st.title("Benchmark Curve")
st.caption("Choose the curve the bond will be valued against.")

if not require_steps((st.session_state.bond_validated, "Bond Input")):
    st.page_link("pages/1_Bond_Input.py", label="← Back to Bond Input")
    st.stop()

curve_source = st.radio(
    "Curve source",
    ["Risk-free curve (Treasuries/Bunds)", "Issuer curve (if available)", "Custom curve (CSV upload)"],
)

par_yields = None

if curve_source == "Risk-free curve (Treasuries/Bunds)":
    par_yields = load_curve_from_csv(DATA_DIR / "sample_curve.csv")

elif curve_source == "Issuer curve (if available)":
    st.info(
        "An issuer-specific curve requires a live data source, which this version does not have "
        "(see `data_interface.fetch_live_curve`). Falling back to the risk-free curve."
    )
    par_yields = load_curve_from_csv(DATA_DIR / "sample_curve.csv")

else:
    uploaded = st.file_uploader("Upload a curve CSV (columns: tenor, rate)", type="csv")
    if uploaded is not None:
        try:
            par_yields = load_curve_from_csv(save_uploaded_csv_to_tempfile(uploaded))
        except ValueError as exc:
            st.error(f"Could not read curve: {exc}")

if par_yields:
    st.subheader("Curve preview")
    preview_df = pd.DataFrame({"Tenor (yrs)": [p.tenor for p in par_yields], "Par yield (%)": [p.rate * 100 for p in par_yields]})
    st.dataframe(preview_df, hide_index=True, width="stretch")

st.divider()

if st.button("Build Curve", type="primary", disabled=par_yields is None):
    curve = bootstrap_zero_curve(par_yields)
    st.session_state.zero_curve = curve
    st.session_state.par_yields = par_yields
    st.session_state.curve_source = curve_source
    st.session_state.simulation_done = False  # inputs changed: invalidate stale results

if st.session_state.zero_curve is not None:
    curve = st.session_state.zero_curve
    st.subheader("Curve summary")
    summary_df = pd.DataFrame(
        {
            "Tenor (yrs)": curve.tenors,
            "Zero rate (%)": [zero_rate(curve, float(t)) * 100 for t in curve.tenors],
            "Discount factor": [discount_factor(curve, float(t)) for t in curve.tenors],
        }
    )
    st.dataframe(summary_df, hide_index=True, width="stretch")

    ax = plot_curve(curve)
    st.pyplot(ax.figure)
    plt.close(ax.figure)

    st.page_link("pages/3_Simulation_Settings.py", label="Next: Simulation Settings →")

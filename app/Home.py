import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
from utils import init_session_state, inject_css

st.set_page_config(page_title="CVA Bond Analytics Engine", layout="wide")
init_session_state()
inject_css()

st.title("CVA Bond Analytics Engine")
st.markdown(
    """
This tool prices a fixed-rate bond against a benchmark curve, simulates a
Hull-White short-rate process to build the bond's exposure profile, computes
a Credit Valuation Adjustment (CVA) for counterparty risk, and compares the
resulting fair value to the observed market price to flag mispricing and
suggest a strategy.

Work through the panels in order: **Bond Input → Benchmark Curve →
Simulation Settings**, then view the **Results Dashboard**.
"""
)

st.divider()

col1, col2, col3 = st.columns(3)
with col1:
    st.page_link("pages/1_Bond_Input.py", label="Bond Input", icon=":material/description:")
with col2:
    st.page_link("pages/2_Benchmark_Curve.py", label="Benchmark Curve", icon=":material/show_chart:")
with col3:
    st.page_link("pages/3_Simulation_Settings.py", label="Simulation & Results", icon=":material/play_circle:")

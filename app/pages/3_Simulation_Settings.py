import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st
from utils import init_session_state, inject_css, require_steps

from cva_engine.bond_pricing import build_cashflow_schedule, duration_convexity, price_bond
from cva_engine.credit_model import build_credit_curve
from cva_engine.cva_module import cva_breakdown
from cva_engine.exposure_engine import compute_exposure_profile, expected_exposure
from cva_engine.mispricing_engine import detect_mispricing, fair_value, suggest_strategy
from cva_engine.rate_model import HullWhiteModel

st.set_page_config(page_title="Simulation Settings | CVA Engine", layout="wide")
init_session_state()
inject_css()

st.title("Simulation Settings")
st.caption("Configure the stochastic interest-rate simulation and run the pricing engine.")

if not require_steps(
    (st.session_state.bond_validated, "Bond Input"),
    (st.session_state.zero_curve is not None, "Benchmark Curve"),
):
    st.page_link("pages/1_Bond_Input.py", label="← Back to Bond Input")
    st.page_link("pages/2_Benchmark_Curve.py", label="← Back to Benchmark Curve")
    st.stop()

model_choice = st.selectbox("Interest-rate model", ["Hull-White-style", "CIR-style", "Simple short-rate model"])
if model_choice != "Hull-White-style":
    st.warning(
        f"'{model_choice}' is not implemented in this version; only Hull-White is available. "
        "Falling back to Hull-White."
    )

col1, col2 = st.columns(2)
with col1:
    hw_a = st.number_input("Mean reversion (a)", min_value=0.001, value=st.session_state.hw_a, step=0.01, format="%.3f")
    n_paths = st.slider("Number of Monte Carlo paths", min_value=500, max_value=20000, value=st.session_state.n_paths, step=500)
with col2:
    hw_sigma = st.number_input("Volatility (sigma)", min_value=0.0001, value=st.session_state.hw_sigma, step=0.001, format="%.4f")
    time_step_choice = st.selectbox("Time step", ["Monthly", "Quarterly"], index=1)

st.divider()

if st.button("Run Simulation", type="primary"):
    with st.spinner("Running Monte Carlo simulation..."):
        bond = st.session_state.bond_spec
        curve = st.session_state.zero_curve
        credit_inputs = st.session_state.credit_inputs
        market_price = st.session_state.market_price

        cashflows = build_cashflow_schedule(bond)
        model_price = price_bond(cashflows, curve)
        duration, convexity = duration_convexity(bond, curve)

        hw_model = HullWhiteModel.from_manual_params(curve, a=hw_a, sigma=hw_sigma)
        maturity_years = cashflows[-1].time
        steps_per_year = 12 if time_step_choice == "Monthly" else 4
        n_steps = max(int(round(maturity_years * steps_per_year)), 1)
        time_grid, rate_paths = hw_model.simulate_paths(n_paths=n_paths, n_steps=n_steps, T=maturity_years, seed=42)
        exposure = compute_exposure_profile(bond, hw_model, rate_paths, time_grid)
        ee = expected_exposure(exposure)

        survival_curve = build_credit_curve(credit_inputs)
        lgd = 1.0 - credit_inputs.recovery_rate
        cva_legs = cva_breakdown(ee, time_grid, survival_curve, curve, lgd)
        cva_total = sum(leg.contribution for leg in cva_legs)

        fv_with_cva = fair_value(bond, curve, cva=cva_total)
        mispricing = detect_mispricing(market_price, fv_with_cva, threshold_pct=0.01)
        strategy_text = suggest_strategy(mispricing)

        st.session_state.update(
            time_grid=time_grid,
            expected_exposure=ee,
            survival_curve=survival_curve,
            cva_total=cva_total,
            cva_legs=cva_legs,
            model_price=model_price,
            fair_value_with_cva=fv_with_cva,
            duration=duration,
            convexity=convexity,
            mispricing_result=mispricing,
            strategy_text=strategy_text,
            hw_a=hw_a,
            hw_sigma=hw_sigma,
            n_paths=n_paths,
            time_step_choice=time_step_choice,
            model_choice=model_choice,
            simulation_done=True,
        )
    st.success("Simulation completed.")

if st.session_state.simulation_done:
    st.page_link("pages/4_Results_Dashboard.py", label="View Results Dashboard →")

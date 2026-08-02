"""CVA Bond Analytics Engine — single-page Streamlit dashboard.

Navigation is a top bar (native st.tabs(), CSS-styled) rather than the
default sidebar; the dark palette and component patterns (topbar, KPI
cards, status pills, Plotly styling) are ported from the RAH dashboard
(Portfolio Construction_Project/app.py). All financial logic is delegated
to ``cva_engine.*`` — this file only wires inputs to that backend and
renders the results.
"""

import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import streamlit as st
from charts import plotly_curve_chart, plotly_exposure_chart, plotly_valuation_bar_chart
from utils import (
    ACCENT,
    GREEN,
    MUTED_2,
    RATING_TO_SPREAD,
    RED,
    format_money,
    format_pct,
    init_session_state,
    inject_css,
    kpi_html,
    require_steps,
    reset_session_state,
    save_uploaded_csv_to_tempfile,
    status_pill_html,
)

from cva_engine.bond_pricing import build_cashflow_schedule, duration_convexity, price_bond
from cva_engine.credit_model import build_credit_curve
from cva_engine.curve_builder import bootstrap_zero_curve, discount_factor, zero_rate
from cva_engine.cva_module import cva_breakdown
from cva_engine.data_interface import BondSpec, CreditInputs, load_curve_from_csv, validate_bond_spec
from cva_engine.exposure_engine import compute_exposure_profile, expected_exposure
from cva_engine.mispricing_engine import BUY, SELL_OR_HEDGE, detect_mispricing, fair_value, suggest_strategy
from cva_engine.rate_model import HullWhiteModel
from cva_engine.reporting import generate_report

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FREQ_MAP = {"Annual": 1, "Semiannual": 2, "Quarterly": 4}

st.set_page_config(page_title="CVA Bond Analytics Engine", layout="wide", initial_sidebar_state="collapsed")
init_session_state()
inject_css()

# ═══════════════════════════════════════════════════════════════
# TOP BAR
# ═══════════════════════════════════════════════════════════════
st.markdown(
    '<div class="cva-topbar">'
    '<span class="cva-wordmark">CVA</span>'
    '<span class="cva-tagline">Bond Analytics Engine — buy-side risk workflow</span>'
    "</div>",
    unsafe_allow_html=True,
)
_, btn_col = st.columns([6, 1])
with btn_col:
    if st.button("↺ Reset", width="stretch", key="_reset"):
        reset_session_state()
        st.rerun()

TABS = ["Overview", "Bond Input", "Benchmark Curve", "Simulation Settings", "Results Dashboard"]
tab_objects = st.tabs(TABS)
tab_map = {t: tab_objects[i] for i, t in enumerate(TABS)}

# ═══════════════════════════════════════════════════════════════
# OVERVIEW
# ═══════════════════════════════════════════════════════════════
# BOND INPUT
# ═══════════════════════════════════════════════════════════════
with tab_map["Bond Input"]:
    st.markdown("## Bond Input")
    st.caption("Enter the bond's characteristics, then validate before moving on.")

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

# ═══════════════════════════════════════════════════════════════
# BENCHMARK CURVE
# ═══════════════════════════════════════════════════════════════
with tab_map["Benchmark Curve"]:
    st.markdown("## Benchmark Curve")
    st.caption("Choose the curve the bond will be valued against.")

    if require_steps((st.session_state.bond_validated, "Bond Input")):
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
            st.markdown("#### Curve preview")
            preview_df = pd.DataFrame(
                {"Tenor (yrs)": [p.tenor for p in par_yields], "Par yield (%)": [p.rate * 100 for p in par_yields]}
            )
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
            st.markdown("#### Curve summary")
            summary_df = pd.DataFrame(
                {
                    "Tenor (yrs)": curve.tenors,
                    "Zero rate (%)": [zero_rate(curve, float(t)) * 100 for t in curve.tenors],
                    "Discount factor": [discount_factor(curve, float(t)) for t in curve.tenors],
                }
            )
            st.dataframe(summary_df, hide_index=True, width="stretch")
            st.plotly_chart(plotly_curve_chart(curve), width="stretch", key="curve_chart_benchmark")

# ═══════════════════════════════════════════════════════════════
# SIMULATION SETTINGS
# ═══════════════════════════════════════════════════════════════
with tab_map["Simulation Settings"]:
    st.markdown("## Simulation Settings")
    st.caption("Configure the stochastic interest-rate simulation and run the pricing engine.")

    if require_steps(
        (st.session_state.bond_validated, "Bond Input"),
        (st.session_state.zero_curve is not None, "Benchmark Curve"),
    ):
        model_choice = st.selectbox("Interest-rate model", ["Hull-White-style", "CIR-style", "Simple short-rate model"])
        if model_choice != "Hull-White-style":
            st.warning(
                f"'{model_choice}' is not implemented in this version; only Hull-White is available. "
                "Falling back to Hull-White."
            )

        col1, col2 = st.columns(2)
        with col1:
            hw_a = st.number_input("Mean reversion (a)", min_value=0.001, value=st.session_state.hw_a, step=0.01, format="%.3f")
            n_paths = st.slider(
                "Number of Monte Carlo paths", min_value=500, max_value=20000, value=st.session_state.n_paths, step=500
            )
        with col2:
            hw_sigma = st.number_input(
                "Volatility (sigma)", min_value=0.0001, value=st.session_state.hw_sigma, step=0.001, format="%.4f"
            )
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
            st.caption("Open the **Results Dashboard** tab above to view the output.")

# ═══════════════════════════════════════════════════════════════
# RESULTS DASHBOARD
# ═══════════════════════════════════════════════════════════════
with tab_map["Results Dashboard"]:
    st.markdown("## Results Dashboard")

    if require_steps((st.session_state.simulation_done, "Simulation Settings")):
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
        st.markdown("### A. Curve Comparison")
        st.caption(
            "Only the risk-free/custom curve selected in the Benchmark Curve tab is shown; "
            "an issuer-specific curve is not available in this version (no live data source)."
        )
        st.plotly_chart(plotly_curve_chart(curve), width="stretch", key="curve_chart_results")
        curve_df = pd.DataFrame(
            {
                "Tenor (yrs)": curve.tenors,
                "Zero rate (%)": [zero_rate(curve, float(t)) * 100 for t in curve.tenors],
                "Discount factor": [discount_factor(curve, float(t)) for t in curve.tenors],
            }
        )
        st.dataframe(curve_df, hide_index=True, width="stretch")

        # --- B) Bond valuation ---
        st.markdown("### B. Bond Valuation")
        gap_color = GREEN if mispricing.signal == BUY else RED if mispricing.signal == SELL_OR_HEDGE else MUTED_2
        cards = (
            kpi_html("Fair value (no CVA)", format_money(model_price, 2))
            + kpi_html("Fair value (with CVA)", format_money(fv_with_cva, 2), color=ACCENT)
            + kpi_html("Market price", format_money(market_price, 2))
            + kpi_html(
                "Mispricing gap", format_money(mispricing.gap, 2), color=gap_color,
                sub=format_pct(mispricing.gap_pct, 2, signed=True),
            )
        )
        st.markdown(f'<div class="kpi-row">{cards}</div>', unsafe_allow_html=True)
        st.plotly_chart(
            plotly_valuation_bar_chart(market_price, model_price, fv_with_cva),
            width="stretch",
            key="valuation_bar_chart",
        )

        cards2 = kpi_html("Modified duration", format_money(st.session_state.duration, 2)) + kpi_html(
            "Convexity", format_money(st.session_state.convexity, 2)
        )
        st.markdown(f'<div class="kpi-row">{cards2}</div>', unsafe_allow_html=True)

        # --- C) Exposure profile ---
        st.markdown("### C. Exposure Profile")
        st.plotly_chart(plotly_exposure_chart(time_grid, ee), width="stretch", key="exposure_chart")
        exposure_df = pd.DataFrame({"Time (yrs)": time_grid, "Expected exposure": ee})
        st.dataframe(exposure_df, hide_index=True, width="stretch", height=250)

        # --- D) CVA breakdown ---
        st.markdown("### D. CVA Breakdown")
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
        st.markdown(f'<div class="kpi-row">{kpi_html("Total CVA", format_money(cva_total, 4))}</div>', unsafe_allow_html=True)

        # --- E) Strategy suggestion ---
        st.markdown("### E. Strategy Suggestion")
        if mispricing.signal == BUY:
            class_label, class_color = "Undervalued", GREEN
        elif mispricing.signal == SELL_OR_HEDGE:
            class_label, class_color = "Overvalued", RED
        else:
            class_label, class_color = "Fairly valued", MUTED_2
        st.markdown(
            f'Classification: {status_pill_html(class_label, class_color)}',
            unsafe_allow_html=True,
        )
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

# ═══════════════════════════════════════════════════════════════
# OVERVIEW
# ═══════════════════════════════════════════════════════════════
# Rendered last (though it's the first, leftmost tab -- tab order comes
# from the TABS list passed to st.tabs(), not code order) so the pipeline
# status below always reflects state changes made earlier in *this same*
# rerun (e.g. clicking "Run Simulation" updates session_state further up
# the script; reading it here rather than before that point avoids a
# one-rerun-stale status).
with tab_map["Overview"]:
    st.markdown("## Overview")
    st.markdown(
        "This tool prices a fixed-rate bond against a benchmark curve, simulates a Hull-White "
        "short-rate process to build the bond's exposure profile, computes a Credit Valuation "
        "Adjustment (CVA) for counterparty risk, and compares the resulting fair value to the "
        "observed market price to flag mispricing and suggest a strategy.\n\n"
        "Work through the tabs above in order: **Bond Input → Benchmark Curve → Simulation "
        "Settings**, then view the **Results Dashboard**."
    )

    st.markdown("### Pipeline status")
    bond_ok = st.session_state.bond_validated
    curve_ok = st.session_state.zero_curve is not None
    sim_ok = st.session_state.simulation_done

    def _status(ok: bool) -> tuple[str, str]:
        return ("Complete", GREEN) if ok else ("Pending", MUTED_2)

    b_label, b_color = _status(bond_ok)
    c_label, c_color = _status(curve_ok)
    s_label, s_color = _status(sim_ok)
    cards = (
        kpi_html("Bond Input", b_label, b_color)
        + kpi_html("Benchmark Curve", c_label, c_color)
        + kpi_html("Simulation", s_label, s_color)
    )
    if sim_ok:
        mispricing = st.session_state.mispricing_result
        if mispricing.signal == BUY:
            class_label, class_color = "Undervalued", GREEN
        elif mispricing.signal == SELL_OR_HEDGE:
            class_label, class_color = "Overvalued", RED
        else:
            class_label, class_color = "Fairly valued", MUTED_2
        cards += kpi_html("Classification", class_label, class_color, sub=format_pct(mispricing.gap_pct, 2, signed=True))
    st.markdown(f'<div class="kpi-row">{cards}</div>', unsafe_allow_html=True)

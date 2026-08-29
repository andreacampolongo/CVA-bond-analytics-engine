from datetime import date

import matplotlib

matplotlib.use("Agg")  # headless backend for tests

import numpy as np
from matplotlib.axes import Axes

from xva_engine.credit_model import build_credit_curve
from xva_engine.curve_builder import bootstrap_zero_curve
from xva_engine.data_interface import BondSpec, CreditInputs, load_curve_from_dict
from xva_engine.mispricing_engine import detect_mispricing, suggest_strategy
from xva_engine.reporting import (
    generate_report,
    plot_curve,
    plot_exposure_profile,
    plot_valuation_comparison,
)


def test_plot_curve_returns_axes():
    curve = bootstrap_zero_curve(load_curve_from_dict({1: 0.03, 5: 0.04, 10: 0.045}))
    ax = plot_curve(curve)
    assert isinstance(ax, Axes)


def test_plot_exposure_profile_returns_axes():
    time_grid = np.linspace(0, 5, 10)
    ee = np.linspace(5, 0, 10)
    ax = plot_exposure_profile(time_grid, ee)
    assert isinstance(ax, Axes)


def test_plot_valuation_comparison_returns_axes():
    ax = plot_valuation_comparison(market_price=98.0, model_price=100.0, model_price_with_cva=99.0)
    assert isinstance(ax, Axes)


def test_generate_report_contains_key_figures():
    bond = BondSpec(
        face_value=100.0,
        coupon_rate=0.04,
        coupon_freq=2,
        issue_date=date(2024, 1, 1),
        maturity_date=date(2029, 1, 1),
    )
    mispricing = detect_mispricing(market_price=98.0, fair_value=100.0)
    strategy = suggest_strategy(mispricing)
    report = generate_report(
        bond,
        market_price=98.0,
        model_price=100.0,
        cva=1.2,
        mispricing=mispricing,
        strategy=strategy,
        duration=4.2,
        convexity=20.1,
    )
    assert "XVA Bond Analytics Engine" in report
    assert "98.0" in report or "98.00" in report
    assert strategy in report
    assert mispricing.signal in report


def test_generate_report_with_full_xva_breakdown():
    bond = BondSpec(
        face_value=100.0,
        coupon_rate=0.04,
        coupon_freq=2,
        issue_date=date(2024, 1, 1),
        maturity_date=date(2029, 1, 1),
    )
    cva, dva, fva, mva, kva = 15.0, 2.0, 4.0, 0.5, 5.0
    total_adjustment = cva - dva + fva + mva + kva
    model_price = 100.0
    mispricing = detect_mispricing(market_price=80.0, fair_value=model_price - total_adjustment)
    strategy = suggest_strategy(mispricing)

    report = generate_report(
        bond,
        market_price=80.0,
        model_price=model_price,
        cva=cva,
        mispricing=mispricing,
        strategy=strategy,
        dva=dva,
        fva=fva,
        mva=mva,
        kva=kva,
    )

    for label in ("CVA:", "DVA:", "FVA:", "MVA:", "KVA:"):
        assert label in report
    expected_fair_value = model_price - total_adjustment
    assert f"{expected_fair_value:10.4f}" in report

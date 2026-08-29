from datetime import date

import numpy as np
import pytest

from xva_engine.credit_model import build_credit_curve
from xva_engine.curve_builder import bootstrap_zero_curve
from xva_engine.data_interface import BondSpec, CreditInputs, load_curve_from_dict
from xva_engine.bond_pricing import build_cashflow_schedule, price_bond
from xva_engine.exposure_engine import compute_value_profile, expected_exposure, expected_negative_exposure
from xva_engine.mispricing_engine import fair_value
from xva_engine.rate_model import HullWhiteModel
from xva_engine.xva.cva import compute_cva
from xva_engine.xva.dva import compute_dva
from xva_engine.xva.fva import compute_fva
from xva_engine.xva.kva import approximate_regulatory_capital, compute_kva
from xva_engine.xva.mva import approximate_initial_margin, compute_mva
from xva_engine.xva.suite import compute_xva_suite


@pytest.fixture
def curve():
    par_yields = load_curve_from_dict({1: 0.03, 2: 0.032, 5: 0.038, 10: 0.042})
    return bootstrap_zero_curve(par_yields)


@pytest.fixture
def bond():
    return BondSpec(
        face_value=100.0,
        coupon_rate=0.04,
        coupon_freq=2,
        issue_date=date(2024, 1, 1),
        maturity_date=date(2029, 1, 1),
        day_count="ACT/365",
    )


@pytest.fixture
def simulation(curve, bond):
    model = HullWhiteModel.from_manual_params(curve, a=0.1, sigma=0.02)
    time_grid, rate_paths = model.simulate_paths(n_paths=1000, n_steps=20, T=5.0, seed=7)
    return model, rate_paths, time_grid


def test_xva_suite_shapes(curve, bond, simulation):
    model, rate_paths, time_grid = simulation
    counterparty_credit = CreditInputs(recovery_rate=0.4, flat_spread=0.02)
    own_credit = CreditInputs(recovery_rate=0.4, flat_spread=0.01)

    result = compute_xva_suite(
        bond, curve, model, rate_paths, time_grid, counterparty_credit, own_credit,
        funding_spread=0.005, capital_hurdle_rate=0.08,
    )

    assert result.time_grid.shape == time_grid.shape
    assert result.expected_exposure.shape == time_grid.shape
    assert result.expected_negative_exposure.shape == time_grid.shape
    assert len(result.cva_legs) == len(time_grid) - 1
    assert len(result.dva_legs) == len(time_grid) - 1
    assert len(result.fva_legs) == len(time_grid) - 1
    assert len(result.mva_legs) == len(time_grid) - 1
    assert len(result.kva_legs) == len(time_grid) - 1


def test_xva_suite_total_adjustment_formula(curve, bond, simulation):
    model, rate_paths, time_grid = simulation
    counterparty_credit = CreditInputs(recovery_rate=0.4, flat_spread=0.02)
    own_credit = CreditInputs(recovery_rate=0.45, flat_spread=0.008)

    result = compute_xva_suite(
        bond, curve, model, rate_paths, time_grid, counterparty_credit, own_credit,
        funding_spread=0.004, capital_hurdle_rate=0.07,
    )

    expected_total = result.cva - result.dva + result.fva + result.mva + result.kva
    assert result.total_adjustment == pytest.approx(expected_total)


def test_xva_suite_matches_calling_modules_directly(curve, bond, simulation):
    model, rate_paths, time_grid = simulation
    counterparty_credit = CreditInputs(recovery_rate=0.4, flat_spread=0.02)
    own_credit = CreditInputs(recovery_rate=0.45, flat_spread=0.008)
    funding_spread, hurdle_rate = 0.004, 0.07

    result = compute_xva_suite(
        bond, curve, model, rate_paths, time_grid, counterparty_credit, own_credit,
        funding_spread=funding_spread, capital_hurdle_rate=hurdle_rate,
    )

    value_matrix = compute_value_profile(bond, model, rate_paths, time_grid)
    ee = expected_exposure(value_matrix)
    ene = expected_negative_exposure(value_matrix)
    counterparty_survival = build_credit_curve(counterparty_credit)
    own_survival = build_credit_curve(own_credit)

    assert np.allclose(result.expected_exposure, ee)
    assert np.allclose(result.expected_negative_exposure, ene)
    assert result.cva == pytest.approx(
        compute_cva(ee, time_grid, counterparty_survival, curve, 1 - counterparty_credit.recovery_rate)
    )
    assert result.dva == pytest.approx(
        compute_dva(ene, time_grid, own_survival, curve, 1 - own_credit.recovery_rate)
    )
    assert result.fva == pytest.approx(compute_fva(ee, ene, time_grid, funding_spread, curve))
    assert result.mva == pytest.approx(
        compute_mva(approximate_initial_margin(ee), time_grid, funding_spread, curve)
    )
    assert result.kva == pytest.approx(
        compute_kva(approximate_regulatory_capital(ee), time_grid, hurdle_rate, curve)
    )


def test_xva_suite_nonnegative_components_except_fva(curve, bond, simulation):
    model, rate_paths, time_grid = simulation
    counterparty_credit = CreditInputs(recovery_rate=0.4, flat_spread=0.02)
    own_credit = CreditInputs(recovery_rate=0.4, flat_spread=0.01)

    result = compute_xva_suite(
        bond, curve, model, rate_paths, time_grid, counterparty_credit, own_credit,
        funding_spread=0.005, capital_hurdle_rate=0.08,
    )

    assert result.cva >= 0.0
    assert result.dva >= 0.0
    assert result.mva >= 0.0
    assert result.kva >= 0.0


def test_xva_suite_total_adjustment_lowers_fair_value_below_risk_free_price(curve, bond, simulation):
    """Economic sanity check, not just an algebraic identity against the
    same formula: for a plain bullet bond (an asset for its whole life, so
    DVA ~ 0) with a real counterparty spread and positive funding/capital
    costs, the all-in fair value must come out *below* the risk-free
    price, not above it. This is the check that would have caught a sign
    error in how ``total_adjustment`` combines the five components."""
    model, rate_paths, time_grid = simulation
    counterparty_credit = CreditInputs(recovery_rate=0.4, flat_spread=0.02)
    own_credit = CreditInputs(recovery_rate=0.4, flat_spread=0.01)

    result = compute_xva_suite(
        bond, curve, model, rate_paths, time_grid, counterparty_credit, own_credit,
        funding_spread=0.005, capital_hurdle_rate=0.08,
    )

    risk_free_price = price_bond(build_cashflow_schedule(bond), curve)
    fv = fair_value(bond, curve, xva_adjustment=result.total_adjustment)

    assert result.total_adjustment > 0.0
    assert fv < risk_free_price

from datetime import date

import numpy as np
import pytest

from xva_engine.bond_pricing import build_cashflow_schedule, price_bond
from xva_engine.curve_builder import bootstrap_zero_curve
from xva_engine.data_interface import BondSpec, load_curve_from_dict
from xva_engine.exposure_engine import compute_value_profile, expected_exposure, expected_negative_exposure
from xva_engine.rate_model import HullWhiteModel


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


def test_value_matrix_shape(curve, bond):
    model = HullWhiteModel.from_manual_params(curve, a=0.1, sigma=0.01)
    time_grid, rate_paths = model.simulate_paths(n_paths=200, n_steps=40, T=5.0, seed=1)
    values = compute_value_profile(bond, model, rate_paths, time_grid)
    assert values.shape == rate_paths.shape


def test_expected_exposure_is_never_negative(curve, bond):
    model = HullWhiteModel.from_manual_params(curve, a=0.1, sigma=0.02)
    time_grid, rate_paths = model.simulate_paths(n_paths=200, n_steps=40, T=5.0, seed=2)
    values = compute_value_profile(bond, model, rate_paths, time_grid)
    assert np.all(expected_exposure(values) >= 0.0)


def test_expected_negative_exposure_is_never_positive(curve, bond):
    model = HullWhiteModel.from_manual_params(curve, a=0.1, sigma=0.02)
    time_grid, rate_paths = model.simulate_paths(n_paths=200, n_steps=40, T=5.0, seed=2)
    values = compute_value_profile(bond, model, rate_paths, time_grid)
    assert np.all(expected_negative_exposure(values) <= 0.0)


def test_value_at_t0_matches_deterministic_price_on_every_path(curve, bond):
    model = HullWhiteModel.from_manual_params(curve, a=0.1, sigma=0.01)
    time_grid, rate_paths = model.simulate_paths(n_paths=50, n_steps=20, T=5.0, seed=3)
    values = compute_value_profile(bond, model, rate_paths, time_grid)
    deterministic_price = price_bond(build_cashflow_schedule(bond), curve)
    assert np.allclose(values[:, 0], deterministic_price, atol=1e-6)


def test_exposure_is_zero_after_maturity(curve, bond):
    model = HullWhiteModel.from_manual_params(curve, a=0.1, sigma=0.01)
    time_grid, rate_paths = model.simulate_paths(n_paths=50, n_steps=60, T=6.0, seed=4)
    values = compute_value_profile(bond, model, rate_paths, time_grid)
    past_maturity = time_grid > 5.0
    assert np.allclose(values[:, past_maturity], 0.0)
    assert np.allclose(expected_exposure(values)[past_maturity], 0.0)
    assert np.allclose(expected_negative_exposure(values)[past_maturity], 0.0)


def test_expected_exposure_shape_and_nonnegativity(curve, bond):
    model = HullWhiteModel.from_manual_params(curve, a=0.1, sigma=0.01)
    time_grid, rate_paths = model.simulate_paths(n_paths=300, n_steps=30, T=5.0, seed=5)
    values = compute_value_profile(bond, model, rate_paths, time_grid)
    ee = expected_exposure(values)
    ene = expected_negative_exposure(values)
    assert ee.shape == time_grid.shape
    assert ene.shape == time_grid.shape
    assert np.all(ee >= 0.0)
    assert np.all(ene <= 0.0)


def test_ee_and_ene_bracket_the_average_value(curve, bond):
    """EE(t) + ENE(t) == mean(value(t)) since max(v,0) + min(v,0) == v for
    every path; a sanity check that the two aggregations are consistent
    slices of the same underlying value profile."""
    model = HullWhiteModel.from_manual_params(curve, a=0.1, sigma=0.02)
    time_grid, rate_paths = model.simulate_paths(n_paths=500, n_steps=20, T=5.0, seed=6)
    values = compute_value_profile(bond, model, rate_paths, time_grid)
    ee = expected_exposure(values)
    ene = expected_negative_exposure(values)
    assert np.allclose(ee + ene, values.mean(axis=0))

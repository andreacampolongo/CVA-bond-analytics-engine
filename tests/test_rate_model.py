import numpy as np
import pytest

from xva_engine.curve_builder import bootstrap_zero_curve, instantaneous_forward
from xva_engine.data_interface import load_curve_from_dict
from xva_engine.rate_model import HullWhiteModel


@pytest.fixture
def curve():
    par_yields = load_curve_from_dict({1: 0.03, 2: 0.032, 5: 0.038, 10: 0.042, 30: 0.045})
    return bootstrap_zero_curve(par_yields)


def test_from_manual_params_validates_inputs(curve):
    with pytest.raises(ValueError):
        HullWhiteModel.from_manual_params(curve, a=0.0, sigma=0.01)
    with pytest.raises(ValueError):
        HullWhiteModel.from_manual_params(curve, a=0.1, sigma=0.0)
    HullWhiteModel.from_manual_params(curve, a=0.1, sigma=0.01)  # should not raise


def test_from_market_calibration_not_implemented(curve):
    with pytest.raises(NotImplementedError):
        HullWhiteModel.from_market_calibration(curve, instruments=[])


def test_simulate_paths_shape(curve):
    model = HullWhiteModel.from_manual_params(curve, a=0.1, sigma=0.01)
    time_grid, paths = model.simulate_paths(n_paths=500, n_steps=50, T=5.0, seed=42)
    assert time_grid.shape == (51,)
    assert paths.shape == (500, 51)
    assert np.allclose(paths[:, 0], paths[0, 0])  # all paths start at r(0)


def test_simulated_mean_matches_forward_curve(curve):
    model = HullWhiteModel.from_manual_params(curve, a=0.1, sigma=0.01)
    time_grid, paths = model.simulate_paths(n_paths=20000, n_steps=20, T=10.0, seed=7)
    mean_path = paths.mean(axis=0)
    forward = np.array([instantaneous_forward(curve, t) for t in time_grid])
    # Monte Carlo noise on the mean ~ sigma/sqrt(a * n_paths); use a generous tolerance.
    assert np.allclose(mean_path, forward, atol=5e-3)


def test_zero_coupon_bond_price_matches_initial_curve_at_t0(curve):
    model = HullWhiteModel.from_manual_params(curve, a=0.1, sigma=0.01)
    r0 = model.initial_short_rate()
    for T in (0.5, 1.0, 3.0, 7.0, 15.0, 25.0):
        price = model.zero_coupon_bond_price(0.0, T, r0)
        assert price == pytest.approx(curve.discount_factor(T), abs=1e-6)


def test_zero_coupon_bond_price_is_one_when_matured(curve):
    model = HullWhiteModel.from_manual_params(curve, a=0.1, sigma=0.01)
    assert model.zero_coupon_bond_price(5.0, 5.0, 0.03) == 1.0
    assert model.zero_coupon_bond_price(6.0, 5.0, 0.03) == 1.0


def test_zero_coupon_bond_price_vectorized_over_paths(curve):
    model = HullWhiteModel.from_manual_params(curve, a=0.1, sigma=0.01)
    r_t = np.array([0.02, 0.03, 0.04])
    prices = model.zero_coupon_bond_price(2.0, 5.0, r_t)
    assert prices.shape == (3,)
    assert np.all(np.diff(prices) < 0)  # higher short rate -> lower bond price

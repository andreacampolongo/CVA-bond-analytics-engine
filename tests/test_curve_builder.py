import numpy as np
import pytest

from cva_engine.curve_builder import (
    ZeroCurve,
    bootstrap_zero_curve,
    discount_factor,
    instantaneous_forward,
    zero_rate,
)
from cva_engine.data_interface import load_curve_from_dict


def reprice_par_bond(curve: ZeroCurve, tenor: float, coupon: float) -> float:
    """Reprice a unit-face annual-coupon bond using the same cashflow
    convention bootstrap_zero_curve assumes, to check round-trip consistency."""
    coupon_dates = [cd for cd in range(1, int(np.floor(tenor)) + 1) if cd < tenor]
    pv = sum(coupon * discount_factor(curve, float(cd)) for cd in coupon_dates)
    pv += (1.0 + coupon) * discount_factor(curve, tenor)
    return pv


def test_bootstrap_flat_curve_gives_flat_zero_rates():
    par_yields = load_curve_from_dict({1: 0.04, 2: 0.04, 5: 0.04, 10: 0.04, 30: 0.04})
    curve = bootstrap_zero_curve(par_yields)
    expected = np.log(1.04)
    for t in curve.tenors:
        assert zero_rate(curve, float(t)) == pytest.approx(expected, abs=1e-8)


def test_bootstrap_reproduces_par_prices():
    par_yields = load_curve_from_dict({1: 0.03, 2: 0.035, 5: 0.04, 10: 0.045, 30: 0.05})
    curve = bootstrap_zero_curve(par_yields)
    for point in par_yields:
        pv = reprice_par_bond(curve, point.tenor, point.rate)
        assert pv == pytest.approx(1.0, abs=1e-8)


def test_discount_factor_monotonically_decreasing():
    par_yields = load_curve_from_dict({1: 0.03, 2: 0.032, 5: 0.038, 10: 0.042, 30: 0.045})
    curve = bootstrap_zero_curve(par_yields)
    grid = np.linspace(0.1, 30, 200)
    dfs = [discount_factor(curve, t) for t in grid]
    assert all(a >= b for a, b in zip(dfs, dfs[1:]))
    assert discount_factor(curve, 0.0) == 1.0


def test_zero_rate_flat_extrapolation_beyond_bounds():
    curve = ZeroCurve(tenors=np.array([1.0, 5.0, 10.0]), zero_rates=np.array([0.03, 0.035, 0.04]))
    assert zero_rate(curve, 0.5) == pytest.approx(0.03)
    assert zero_rate(curve, 20.0) == pytest.approx(0.04)


def test_instantaneous_forward_matches_zero_rate_on_flat_curve():
    curve = ZeroCurve(tenors=np.array([1.0, 5.0, 10.0, 30.0]), zero_rates=np.array([0.03] * 4))
    for t in (0.5, 2.0, 7.0, 15.0):
        assert instantaneous_forward(curve, t) == pytest.approx(0.03, abs=1e-4)

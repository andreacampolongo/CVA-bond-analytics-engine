from datetime import date

import numpy as np
import pytest

from cva_engine.bond_pricing import (
    build_cashflow_schedule,
    bond_yield,
    duration_convexity,
    price_bond,
    price_bond_pathwise,
)
from cva_engine.curve_builder import bootstrap_zero_curve
from cva_engine.data_interface import BondSpec, load_curve_from_dict
from cva_engine.rate_model import HullWhiteModel


@pytest.fixture
def curve():
    par_yields = load_curve_from_dict({1: 0.03, 2: 0.032, 5: 0.038, 10: 0.042, 30: 0.045})
    return bootstrap_zero_curve(par_yields)


def make_bond(**overrides) -> BondSpec:
    defaults = dict(
        face_value=100.0,
        coupon_rate=0.05,
        coupon_freq=1,
        issue_date=date(2024, 1, 1),
        maturity_date=date(2029, 1, 1),
        day_count="ACT/365",
    )
    defaults.update(overrides)
    return BondSpec(**defaults)


def test_build_cashflow_schedule_annual_bond():
    bond = make_bond()
    cfs = build_cashflow_schedule(bond)
    assert len(cfs) == 5
    for cf in cfs[:-1]:
        assert cf.amount == pytest.approx(5.0)
    assert cfs[-1].amount == pytest.approx(105.0)
    times = [cf.time for cf in cfs]
    assert times == sorted(times)
    assert times[-1] == pytest.approx(5.0, abs=0.02)


def test_build_cashflow_schedule_semiannual_bond():
    bond = make_bond(coupon_rate=0.04, coupon_freq=2)
    cfs = build_cashflow_schedule(bond)
    assert len(cfs) == 10
    for cf in cfs[:-1]:
        assert cf.amount == pytest.approx(2.0)
    assert cfs[-1].amount == pytest.approx(102.0)


def test_price_bond_zero_coupon_matches_discount_factor(curve):
    # coupon_rate=0.0 still schedules annual payment dates with $0 coupons;
    # only the final cashflow (face value at maturity) is non-zero.
    bond = make_bond(coupon_rate=0.0)
    cfs = build_cashflow_schedule(bond)
    assert all(cf.amount == 0.0 for cf in cfs[:-1])
    assert cfs[-1].amount == pytest.approx(bond.face_value)
    price = price_bond(cfs, curve)
    expected = bond.face_value * curve.discount_factor(cfs[-1].time)
    assert price == pytest.approx(expected)


def test_bond_yield_recovers_known_flat_rate():
    bond = make_bond()
    cfs = build_cashflow_schedule(bond)
    z_true = 0.04
    price = sum(cf.amount * np.exp(-z_true * cf.time) for cf in cfs)
    z_hat = bond_yield(price, cfs)
    assert z_hat == pytest.approx(z_true, abs=1e-8)


def test_duration_convexity_zero_coupon_bond_equals_maturity(curve):
    bond = make_bond(coupon_rate=0.0)
    duration, convexity = duration_convexity(bond, curve)
    T = build_cashflow_schedule(bond)[-1].time  # only the maturity cashflow is non-zero
    assert duration == pytest.approx(T, abs=1e-6)
    assert convexity == pytest.approx(T**2, abs=1e-6)


def test_price_bond_pathwise_matches_deterministic_price_at_t0(curve):
    bond = make_bond()
    cfs = build_cashflow_schedule(bond)
    model = HullWhiteModel.from_manual_params(curve, a=0.1, sigma=0.01)
    r0 = model.initial_short_rate()
    pathwise_price = price_bond_pathwise(cfs, model, t=0.0, r_t=r0)
    deterministic_price = price_bond(cfs, curve)
    assert pathwise_price == pytest.approx(deterministic_price, abs=1e-6)


def test_price_bond_pathwise_zero_after_last_cashflow(curve):
    bond = make_bond()
    cfs = build_cashflow_schedule(bond)
    model = HullWhiteModel.from_manual_params(curve, a=0.1, sigma=0.01)
    result = price_bond_pathwise(cfs, model, t=100.0, r_t=np.array([0.02, 0.03]))
    assert np.allclose(result, 0.0)

import numpy as np
import pytest

from xva_engine.curve_builder import ZeroCurve
from xva_engine.xva.kva import approximate_regulatory_capital, compute_kva, kva_breakdown


def test_approximate_regulatory_capital_is_flat_fraction_of_ee():
    ee = np.array([0.0, 10.0, 8.0])
    capital = approximate_regulatory_capital(ee, capital_ratio=0.08)
    assert np.allclose(capital, [0.0, 0.8, 0.64])


def test_approximate_regulatory_capital_rejects_negative_ratio():
    with pytest.raises(ValueError):
        approximate_regulatory_capital(np.array([1.0]), capital_ratio=-0.01)


def test_compute_kva_matches_hand_calculation():
    time_grid = np.array([0.0, 1.0, 2.0])
    capital_profile = np.array([0.0, 0.8, 0.64])
    discount_curve = ZeroCurve(tenors=np.array([1.0, 2.0]), zero_rates=np.array([0.03, 0.03]))
    hurdle_rate = 0.08

    df1, df2 = np.exp(-0.03 * 1.0), np.exp(-0.03 * 2.0)
    expected = 0.8 * 0.08 * df1 * 1.0 + 0.64 * 0.08 * df2 * 1.0

    kva = compute_kva(capital_profile, time_grid, hurdle_rate, discount_curve)
    assert kva == pytest.approx(expected)


def test_compute_kva_is_zero_when_hurdle_rate_is_zero():
    time_grid = np.array([0.0, 1.0, 2.0])
    capital_profile = np.array([0.0, 0.8, 0.64])
    discount_curve = ZeroCurve(tenors=np.array([1.0, 2.0]), zero_rates=np.array([0.03, 0.03]))
    assert compute_kva(capital_profile, time_grid, 0.0, discount_curve) == 0.0


def test_kva_breakdown_legs_sum_to_compute_kva():
    time_grid = np.array([0.0, 1.0, 2.0, 5.0])
    capital_profile = np.array([0.0, 0.7, 0.5, 0.2])
    discount_curve = ZeroCurve(tenors=np.array([1.0, 2.0, 5.0]), zero_rates=np.array([0.03] * 3))
    hurdle_rate = 0.06

    legs = kva_breakdown(capital_profile, time_grid, hurdle_rate, discount_curve)
    total = compute_kva(capital_profile, time_grid, hurdle_rate, discount_curve)

    assert len(legs) == 3
    assert sum(leg.contribution for leg in legs) == pytest.approx(total)
    for leg in legs:
        assert leg.contribution == pytest.approx(
            leg.capital * leg.hurdle_rate * leg.discount_factor * leg.year_fraction
        )


def test_compute_kva_rejects_mismatched_lengths():
    discount_curve = ZeroCurve(tenors=np.array([1.0]), zero_rates=np.array([0.03]))
    with pytest.raises(ValueError):
        compute_kva(np.array([1.0, 2.0, 3.0]), np.array([0.0, 1.0]), 0.08, discount_curve)

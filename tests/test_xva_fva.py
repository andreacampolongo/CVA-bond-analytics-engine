import numpy as np
import pytest

from xva_engine.curve_builder import ZeroCurve
from xva_engine.xva.fva import compute_fva, fva_breakdown


def test_compute_fva_matches_hand_calculation():
    time_grid = np.array([0.0, 1.0, 2.0])
    ee = np.array([0.0, 10.0, 8.0])
    ene = np.array([0.0, -2.0, -3.0])
    discount_curve = ZeroCurve(tenors=np.array([1.0, 2.0]), zero_rates=np.array([0.03, 0.03]))
    funding_spread = 0.01

    df1, df2 = np.exp(-0.03 * 1.0), np.exp(-0.03 * 2.0)
    expected = 8.0 * 0.01 * df1 * 1.0 + 5.0 * 0.01 * df2 * 1.0

    fva = compute_fva(ee, ene, time_grid, funding_spread, discount_curve)
    assert fva == pytest.approx(expected)


def test_compute_fva_is_zero_when_spread_is_zero():
    time_grid = np.array([0.0, 1.0, 2.0])
    ee = np.array([0.0, 10.0, 8.0])
    ene = np.array([0.0, -2.0, -3.0])
    discount_curve = ZeroCurve(tenors=np.array([1.0, 2.0]), zero_rates=np.array([0.03, 0.03]))
    assert compute_fva(ee, ene, time_grid, 0.0, discount_curve) == 0.0


def test_compute_fva_is_negative_when_net_exposure_is_negative():
    """A position that's mostly a liability (|ENE| > EE) is a funding
    benefit: negative FVA contribution."""
    time_grid = np.array([0.0, 1.0, 2.0])
    ee = np.array([0.0, 1.0, 1.0])
    ene = np.array([0.0, -10.0, -8.0])
    discount_curve = ZeroCurve(tenors=np.array([1.0, 2.0]), zero_rates=np.array([0.03, 0.03]))
    assert compute_fva(ee, ene, time_grid, 0.01, discount_curve) < 0.0


def test_fva_breakdown_legs_sum_to_compute_fva():
    time_grid = np.array([0.0, 1.0, 2.0, 5.0])
    ee = np.array([0.0, 9.0, 7.0, 3.0])
    ene = np.array([0.0, -1.0, -2.0, -1.0])
    discount_curve = ZeroCurve(tenors=np.array([1.0, 2.0, 5.0]), zero_rates=np.array([0.03] * 3))
    funding_spread = 0.006

    legs = fva_breakdown(ee, ene, time_grid, funding_spread, discount_curve)
    total = compute_fva(ee, ene, time_grid, funding_spread, discount_curve)

    assert len(legs) == 3
    assert sum(leg.contribution for leg in legs) == pytest.approx(total)
    for leg in legs:
        assert leg.year_fraction == pytest.approx(leg.t_end - leg.t_start)
        assert leg.contribution == pytest.approx(
            leg.net_funding_exposure * leg.funding_spread * leg.discount_factor * leg.year_fraction
        )


def test_compute_fva_rejects_mismatched_lengths():
    discount_curve = ZeroCurve(tenors=np.array([1.0]), zero_rates=np.array([0.03]))
    with pytest.raises(ValueError):
        compute_fva(np.array([1.0, 2.0, 3.0]), np.array([0.0, -1.0]), np.array([0.0, 1.0]), 0.01, discount_curve)

import numpy as np
import pytest

from xva_engine.curve_builder import ZeroCurve
from xva_engine.xva.mva import approximate_initial_margin, compute_mva, mva_breakdown


def test_approximate_initial_margin_is_flat_multiple_of_ee():
    ee = np.array([0.0, 10.0, 8.0])
    im = approximate_initial_margin(ee, multiplier=0.2)
    assert np.allclose(im, [0.0, 2.0, 1.6])


def test_approximate_initial_margin_rejects_negative_multiplier():
    with pytest.raises(ValueError):
        approximate_initial_margin(np.array([1.0]), multiplier=-0.1)


def test_compute_mva_matches_hand_calculation():
    time_grid = np.array([0.0, 1.0, 2.0])
    im_profile = np.array([0.0, 5.0, 4.0])
    discount_curve = ZeroCurve(tenors=np.array([1.0, 2.0]), zero_rates=np.array([0.03, 0.03]))
    funding_spread = 0.01

    df1, df2 = np.exp(-0.03 * 1.0), np.exp(-0.03 * 2.0)
    expected = 5.0 * 0.01 * df1 * 1.0 + 4.0 * 0.01 * df2 * 1.0

    mva = compute_mva(im_profile, time_grid, funding_spread, discount_curve)
    assert mva == pytest.approx(expected)


def test_compute_mva_is_zero_when_spread_is_zero():
    time_grid = np.array([0.0, 1.0, 2.0])
    im_profile = np.array([0.0, 5.0, 4.0])
    discount_curve = ZeroCurve(tenors=np.array([1.0, 2.0]), zero_rates=np.array([0.03, 0.03]))
    assert compute_mva(im_profile, time_grid, 0.0, discount_curve) == 0.0


def test_mva_breakdown_legs_sum_to_compute_mva():
    time_grid = np.array([0.0, 1.0, 2.0, 5.0])
    im_profile = np.array([0.0, 4.0, 3.0, 1.0])
    discount_curve = ZeroCurve(tenors=np.array([1.0, 2.0, 5.0]), zero_rates=np.array([0.03] * 3))
    funding_spread = 0.006

    legs = mva_breakdown(im_profile, time_grid, funding_spread, discount_curve)
    total = compute_mva(im_profile, time_grid, funding_spread, discount_curve)

    assert len(legs) == 3
    assert sum(leg.contribution for leg in legs) == pytest.approx(total)
    for leg in legs:
        assert leg.contribution == pytest.approx(
            leg.initial_margin * leg.funding_spread * leg.discount_factor * leg.year_fraction
        )


def test_compute_mva_rejects_mismatched_lengths():
    discount_curve = ZeroCurve(tenors=np.array([1.0]), zero_rates=np.array([0.03]))
    with pytest.raises(ValueError):
        compute_mva(np.array([1.0, 2.0, 3.0]), np.array([0.0, 1.0]), 0.01, discount_curve)

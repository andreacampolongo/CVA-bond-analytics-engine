import numpy as np
import pytest

from cva_engine.credit_model import build_credit_curve
from cva_engine.curve_builder import ZeroCurve
from cva_engine.cva_module import cva_breakdown, compute_cva
from cva_engine.data_interface import CreditInputs


def test_compute_cva_matches_hand_calculation():
    time_grid = np.array([0.0, 1.0, 2.0])
    expected_exposure = np.array([10.0, 8.0, 6.0])
    survival_curve = build_credit_curve(CreditInputs(recovery_rate=0.4, flat_spread=0.02))
    discount_curve = ZeroCurve(tenors=np.array([1.0, 2.0]), zero_rates=np.array([0.03, 0.03]))
    lgd = 1.0 - 0.4

    h = 0.02 / 0.6
    q0, q1, q2 = 1.0, np.exp(-h * 1.0), np.exp(-h * 2.0)
    df1, df2 = np.exp(-0.03 * 1.0), np.exp(-0.03 * 2.0)
    expected = lgd * (8.0 * (q0 - q1) * df1 + 6.0 * (q1 - q2) * df2)

    cva = compute_cva(expected_exposure, time_grid, survival_curve, discount_curve, lgd)
    assert cva == pytest.approx(expected)


def test_compute_cva_is_zero_when_lgd_is_zero():
    time_grid = np.array([0.0, 1.0, 2.0])
    expected_exposure = np.array([10.0, 8.0, 6.0])
    survival_curve = build_credit_curve(CreditInputs(recovery_rate=0.4, flat_spread=0.02))
    discount_curve = ZeroCurve(tenors=np.array([1.0, 2.0]), zero_rates=np.array([0.03, 0.03]))
    assert compute_cva(expected_exposure, time_grid, survival_curve, discount_curve, lgd=0.0) == 0.0


@pytest.mark.parametrize("lgd", [-0.1, 1.1])
def test_compute_cva_rejects_invalid_lgd(lgd):
    time_grid = np.array([0.0, 1.0])
    expected_exposure = np.array([10.0, 8.0])
    survival_curve = build_credit_curve(CreditInputs(recovery_rate=0.4, flat_spread=0.02))
    discount_curve = ZeroCurve(tenors=np.array([1.0]), zero_rates=np.array([0.03]))
    with pytest.raises(ValueError):
        compute_cva(expected_exposure, time_grid, survival_curve, discount_curve, lgd)


def test_compute_cva_increases_with_wider_credit_spread():
    time_grid = np.array([0.0, 1.0, 2.0, 5.0])
    expected_exposure = np.array([10.0, 9.0, 7.0, 3.0])
    discount_curve = ZeroCurve(tenors=np.array([1.0, 2.0, 5.0]), zero_rates=np.array([0.03] * 3))

    tight = build_credit_curve(CreditInputs(recovery_rate=0.4, flat_spread=0.01))
    wide = build_credit_curve(CreditInputs(recovery_rate=0.4, flat_spread=0.05))

    cva_tight = compute_cva(expected_exposure, time_grid, tight, discount_curve, lgd=0.6)
    cva_wide = compute_cva(expected_exposure, time_grid, wide, discount_curve, lgd=0.6)
    assert cva_wide > cva_tight


def test_compute_cva_rejects_mismatched_lengths():
    survival_curve = build_credit_curve(CreditInputs(recovery_rate=0.4, flat_spread=0.02))
    discount_curve = ZeroCurve(tenors=np.array([1.0]), zero_rates=np.array([0.03]))
    with pytest.raises(ValueError):
        compute_cva(np.array([1.0, 2.0, 3.0]), np.array([0.0, 1.0]), survival_curve, discount_curve, lgd=0.5)


def test_cva_breakdown_legs_sum_to_compute_cva():
    time_grid = np.array([0.0, 1.0, 2.0, 5.0])
    expected_exposure = np.array([10.0, 9.0, 7.0, 3.0])
    survival_curve = build_credit_curve(CreditInputs(recovery_rate=0.4, flat_spread=0.02))
    discount_curve = ZeroCurve(tenors=np.array([1.0, 2.0, 5.0]), zero_rates=np.array([0.03] * 3))
    lgd = 0.6

    legs = cva_breakdown(expected_exposure, time_grid, survival_curve, discount_curve, lgd)
    total = compute_cva(expected_exposure, time_grid, survival_curve, discount_curve, lgd)

    assert len(legs) == 3
    assert sum(leg.contribution for leg in legs) == pytest.approx(total)
    for leg in legs:
        assert leg.lgd == lgd
        assert leg.contribution == pytest.approx(
            leg.lgd * leg.expected_exposure * leg.default_prob * leg.discount_factor
        )


def test_cva_breakdown_matches_hand_calculation():
    time_grid = np.array([0.0, 1.0, 2.0])
    expected_exposure = np.array([10.0, 8.0, 6.0])
    survival_curve = build_credit_curve(CreditInputs(recovery_rate=0.4, flat_spread=0.02))
    discount_curve = ZeroCurve(tenors=np.array([1.0, 2.0]), zero_rates=np.array([0.03, 0.03]))
    lgd = 0.6

    legs = cva_breakdown(expected_exposure, time_grid, survival_curve, discount_curve, lgd)

    h = 0.02 / 0.6
    q0, q1, q2 = 1.0, np.exp(-h * 1.0), np.exp(-h * 2.0)
    df1, df2 = np.exp(-0.03 * 1.0), np.exp(-0.03 * 2.0)

    assert legs[0].t_start == 0.0 and legs[0].t_end == 1.0
    assert legs[0].default_prob == pytest.approx(q0 - q1)
    assert legs[0].discount_factor == pytest.approx(df1)
    assert legs[0].contribution == pytest.approx(lgd * 8.0 * (q0 - q1) * df1)

    assert legs[1].t_start == 1.0 and legs[1].t_end == 2.0
    assert legs[1].default_prob == pytest.approx(q1 - q2)
    assert legs[1].discount_factor == pytest.approx(df2)
    assert legs[1].contribution == pytest.approx(lgd * 6.0 * (q1 - q2) * df2)

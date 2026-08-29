import numpy as np
import pytest

from xva_engine.credit_model import build_credit_curve
from xva_engine.curve_builder import ZeroCurve
from xva_engine.data_interface import CreditInputs
from xva_engine.xva.dva import dva_breakdown, compute_dva


def test_compute_dva_matches_hand_calculation():
    time_grid = np.array([0.0, 1.0, 2.0])
    ene = np.array([-10.0, -8.0, -6.0])  # bank owes the counterparty
    own_survival = build_credit_curve(CreditInputs(recovery_rate=0.4, flat_spread=0.02))
    discount_curve = ZeroCurve(tenors=np.array([1.0, 2.0]), zero_rates=np.array([0.03, 0.03]))
    lgd = 1.0 - 0.4

    h = 0.02 / 0.6
    q0, q1, q2 = 1.0, np.exp(-h * 1.0), np.exp(-h * 2.0)
    df1, df2 = np.exp(-0.03 * 1.0), np.exp(-0.03 * 2.0)
    expected = lgd * (8.0 * (q0 - q1) * df1 + 6.0 * (q1 - q2) * df2)

    dva = compute_dva(ene, time_grid, own_survival, discount_curve, lgd)
    assert dva == pytest.approx(expected)


def test_compute_dva_is_zero_when_lgd_is_zero():
    time_grid = np.array([0.0, 1.0, 2.0])
    ene = np.array([-10.0, -8.0, -6.0])
    own_survival = build_credit_curve(CreditInputs(recovery_rate=0.4, flat_spread=0.02))
    discount_curve = ZeroCurve(tenors=np.array([1.0, 2.0]), zero_rates=np.array([0.03, 0.03]))
    assert compute_dva(ene, time_grid, own_survival, discount_curve, own_lgd=0.0) == 0.0


def test_compute_dva_is_zero_when_never_negative():
    time_grid = np.array([0.0, 1.0, 2.0])
    ene = np.array([0.0, 0.0, 0.0])  # bank never owes the counterparty
    own_survival = build_credit_curve(CreditInputs(recovery_rate=0.4, flat_spread=0.02))
    discount_curve = ZeroCurve(tenors=np.array([1.0, 2.0]), zero_rates=np.array([0.03, 0.03]))
    assert compute_dva(ene, time_grid, own_survival, discount_curve, own_lgd=0.6) == 0.0


def test_compute_dva_increases_with_wider_own_credit_spread():
    time_grid = np.array([0.0, 1.0, 2.0, 5.0])
    ene = np.array([-10.0, -9.0, -7.0, -3.0])
    discount_curve = ZeroCurve(tenors=np.array([1.0, 2.0, 5.0]), zero_rates=np.array([0.03] * 3))

    tight = build_credit_curve(CreditInputs(recovery_rate=0.4, flat_spread=0.01))
    wide = build_credit_curve(CreditInputs(recovery_rate=0.4, flat_spread=0.05))

    dva_tight = compute_dva(ene, time_grid, tight, discount_curve, own_lgd=0.6)
    dva_wide = compute_dva(ene, time_grid, wide, discount_curve, own_lgd=0.6)
    assert dva_wide > dva_tight


def test_dva_breakdown_legs_sum_to_compute_dva_and_keep_ene_sign():
    time_grid = np.array([0.0, 1.0, 2.0, 5.0])
    ene = np.array([-10.0, -9.0, -7.0, -3.0])
    own_survival = build_credit_curve(CreditInputs(recovery_rate=0.4, flat_spread=0.02))
    discount_curve = ZeroCurve(tenors=np.array([1.0, 2.0, 5.0]), zero_rates=np.array([0.03] * 3))
    lgd = 0.6

    legs = dva_breakdown(ene, time_grid, own_survival, discount_curve, lgd)
    total = compute_dva(ene, time_grid, own_survival, discount_curve, lgd)

    assert len(legs) == 3
    assert sum(leg.contribution for leg in legs) == pytest.approx(total)
    for leg in legs:
        assert leg.expected_negative_exposure <= 0.0
        assert leg.contribution >= 0.0
        assert leg.contribution == pytest.approx(
            leg.lgd * (-leg.expected_negative_exposure) * leg.default_prob * leg.discount_factor
        )


def test_compute_dva_rejects_mismatched_lengths():
    own_survival = build_credit_curve(CreditInputs(recovery_rate=0.4, flat_spread=0.02))
    discount_curve = ZeroCurve(tenors=np.array([1.0]), zero_rates=np.array([0.03]))
    with pytest.raises(ValueError):
        compute_dva(np.array([-1.0, -2.0, -3.0]), np.array([0.0, 1.0]), own_survival, discount_curve, own_lgd=0.5)

import numpy as np
import pytest

from cva_engine.credit_model import build_credit_curve, hazard_rate_from_spread
from cva_engine.data_interface import CreditInputs


def test_hazard_rate_from_spread_formula():
    assert hazard_rate_from_spread(0.02, 0.4) == pytest.approx(0.02 / 0.6)


@pytest.mark.parametrize("recovery_rate", [1.0, 1.5])
def test_hazard_rate_from_spread_rejects_invalid_recovery(recovery_rate):
    with pytest.raises(ValueError):
        hazard_rate_from_spread(0.02, recovery_rate)


def test_hazard_rate_from_spread_rejects_negative_spread():
    with pytest.raises(ValueError):
        hazard_rate_from_spread(-0.01, 0.4)


def test_flat_spread_survival_curve_matches_analytic_formula():
    credit_inputs = CreditInputs(recovery_rate=0.4, flat_spread=0.03)
    curve = build_credit_curve(credit_inputs)
    h = hazard_rate_from_spread(0.03, 0.4)
    for t in (0.5, 1.0, 3.0, 10.0):
        assert curve.survival_prob(t) == pytest.approx(np.exp(-h * t))


def test_survival_prob_at_zero_is_one():
    credit_inputs = CreditInputs(recovery_rate=0.4, flat_spread=0.03)
    curve = build_credit_curve(credit_inputs)
    assert curve.survival_prob(0.0) == pytest.approx(1.0)


def test_term_structure_survival_curve_is_monotonically_decreasing():
    credit_inputs = CreditInputs(recovery_rate=0.4, spreads={1: 0.01, 5: 0.02, 10: 0.035})
    curve = build_credit_curve(credit_inputs)
    grid = np.linspace(0.1, 10, 100)
    survival = [curve.survival_prob(t) for t in grid]
    assert all(a >= b for a, b in zip(survival, survival[1:]))


def test_default_prob_between_partitions_sum_to_total():
    credit_inputs = CreditInputs(recovery_rate=0.4, spreads={1: 0.01, 5: 0.02, 10: 0.035})
    curve = build_credit_curve(credit_inputs)
    grid = [0.0, 1.0, 2.0, 5.0, 10.0]
    total = sum(curve.default_prob_between(grid[i], grid[i + 1]) for i in range(len(grid) - 1))
    assert total == pytest.approx(1.0 - curve.survival_prob(10.0), abs=1e-10)

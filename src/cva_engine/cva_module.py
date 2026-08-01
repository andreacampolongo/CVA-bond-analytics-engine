"""Credit Valuation Adjustment computation from an expected exposure
profile and a counterparty survival curve.
"""

from __future__ import annotations

import numpy as np

from cva_engine.credit_model import SurvivalCurve
from cva_engine.curve_builder import ZeroCurve


def compute_cva(
    expected_exposure: np.ndarray,
    time_grid: np.ndarray,
    survival_curve: SurvivalCurve,
    discount_curve: ZeroCurve,
    lgd: float,
) -> float:
    """Discrete CVA formula:

    CVA = LGD * sum_i EE(t_i) * (Q(t_{i-1}) - Q(t_i)) * DF(t_i)

    ``expected_exposure`` and ``time_grid`` must have the same length and
    share index ``i``; the sum runs over grid steps i=1..N (t_0 is assumed
    to be time 0 and contributes no default-probability mass before it).
    """
    if not (0.0 <= lgd <= 1.0):
        raise ValueError(f"lgd must be in [0, 1], got {lgd}")
    if len(expected_exposure) != len(time_grid):
        raise ValueError("expected_exposure and time_grid must have the same length")

    cva = 0.0
    for i in range(1, len(time_grid)):
        t_prev, t = float(time_grid[i - 1]), float(time_grid[i])
        default_prob = survival_curve.survival_prob(t_prev) - survival_curve.survival_prob(t)
        discount_factor = discount_curve.discount_factor(t)
        cva += expected_exposure[i] * default_prob * discount_factor

    return lgd * cva

"""Credit Valuation Adjustment computation from an expected exposure
profile and a counterparty survival curve.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cva_engine.credit_model import SurvivalCurve
from cva_engine.curve_builder import ZeroCurve


@dataclass(frozen=True)
class CvaLeg:
    """One term of the discrete CVA sum, for a (t_start, t_end] grid step."""

    t_start: float
    t_end: float
    expected_exposure: float
    default_prob: float  # Q(t_start) - Q(t_end)
    discount_factor: float  # DF(t_end)
    lgd: float
    contribution: float  # lgd * expected_exposure * default_prob * discount_factor


def cva_breakdown(
    expected_exposure: np.ndarray,
    time_grid: np.ndarray,
    survival_curve: SurvivalCurve,
    discount_curve: ZeroCurve,
    lgd: float,
) -> list[CvaLeg]:
    """Per-step legs of the discrete CVA formula:

    CVA = LGD * sum_i EE(t_i) * (Q(t_{i-1}) - Q(t_i)) * DF(t_i)

    ``expected_exposure`` and ``time_grid`` must have the same length and
    share index ``i``; legs run over grid steps i=1..N (t_0 is assumed to
    be time 0 and contributes no default-probability mass before it).
    ``compute_cva`` sums these legs' ``contribution``; this function exists
    separately so callers (e.g. a UI results table) can show the
    incremental contribution of each time step.
    """
    if not (0.0 <= lgd <= 1.0):
        raise ValueError(f"lgd must be in [0, 1], got {lgd}")
    if len(expected_exposure) != len(time_grid):
        raise ValueError("expected_exposure and time_grid must have the same length")

    legs = []
    for i in range(1, len(time_grid)):
        t_prev, t = float(time_grid[i - 1]), float(time_grid[i])
        default_prob = survival_curve.survival_prob(t_prev) - survival_curve.survival_prob(t)
        discount_factor = discount_curve.discount_factor(t)
        contribution = lgd * expected_exposure[i] * default_prob * discount_factor
        legs.append(
            CvaLeg(
                t_start=t_prev,
                t_end=t,
                expected_exposure=float(expected_exposure[i]),
                default_prob=float(default_prob),
                discount_factor=float(discount_factor),
                lgd=lgd,
                contribution=float(contribution),
            )
        )
    return legs


def compute_cva(
    expected_exposure: np.ndarray,
    time_grid: np.ndarray,
    survival_curve: SurvivalCurve,
    discount_curve: ZeroCurve,
    lgd: float,
) -> float:
    """Discrete CVA formula (see ``cva_breakdown`` for the per-step legs):

    CVA = LGD * sum_i EE(t_i) * (Q(t_{i-1}) - Q(t_i)) * DF(t_i)
    """
    legs = cva_breakdown(expected_exposure, time_grid, survival_curve, discount_curve, lgd)
    return sum(leg.contribution for leg in legs)

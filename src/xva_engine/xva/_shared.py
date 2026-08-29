"""Computation shared by ``cva`` and ``dva``: both are a discrete sum of
(non-negative) exposure * default-probability * discount-factor, differing
only in whose exposure/survival curve is used. ``fva``/``mva``/``kva`` are
a different (time-accrual) shape and have their own loops, not this one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from xva_engine.credit_model import SurvivalCurve
from xva_engine.curve_builder import ZeroCurve


@dataclass(frozen=True)
class DiscreteDefaultPvLeg:
    t_start: float
    t_end: float
    exposure: float
    default_prob: float  # Q(t_start) - Q(t_end)
    discount_factor: float  # DF(t_end)
    lgd: float
    contribution: float  # lgd * exposure * default_prob * discount_factor


def discrete_default_pv(
    exposure: np.ndarray,
    time_grid: np.ndarray,
    survival_curve: SurvivalCurve,
    discount_curve: ZeroCurve,
    lgd: float,
) -> list[DiscreteDefaultPvLeg]:
    """Per-step legs of:

    LGD * sum_i exposure(t_i) * (Q(t_{i-1}) - Q(t_i)) * DF(t_i)

    ``exposure`` must already be non-negative (callers pass EE(t) for CVA,
    or the magnitude ``-ENE(t)`` for DVA) and share ``time_grid``'s length;
    legs run over grid steps i=1..N (t_0 is time 0, contributing no
    default-probability mass before it).
    """
    if not (0.0 <= lgd <= 1.0):
        raise ValueError(f"lgd must be in [0, 1], got {lgd}")
    if len(exposure) != len(time_grid):
        raise ValueError("exposure and time_grid must have the same length")

    legs = []
    for i in range(1, len(time_grid)):
        t_prev, t = float(time_grid[i - 1]), float(time_grid[i])
        default_prob = survival_curve.survival_prob(t_prev) - survival_curve.survival_prob(t)
        discount_factor = discount_curve.discount_factor(t)
        contribution = lgd * exposure[i] * default_prob * discount_factor
        legs.append(
            DiscreteDefaultPvLeg(
                t_start=t_prev,
                t_end=t,
                exposure=float(exposure[i]),
                default_prob=float(default_prob),
                discount_factor=float(discount_factor),
                lgd=lgd,
                contribution=float(contribution),
            )
        )
    return legs

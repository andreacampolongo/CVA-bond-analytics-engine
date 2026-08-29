"""Credit Valuation Adjustment computation from an expected exposure
profile and a counterparty survival curve.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from xva_engine.credit_model import SurvivalCurve
from xva_engine.curve_builder import ZeroCurve
from xva_engine.xva._shared import discrete_default_pv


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
    legs = discrete_default_pv(expected_exposure, time_grid, survival_curve, discount_curve, lgd)
    return [
        CvaLeg(
            t_start=leg.t_start,
            t_end=leg.t_end,
            expected_exposure=leg.exposure,
            default_prob=leg.default_prob,
            discount_factor=leg.discount_factor,
            lgd=leg.lgd,
            contribution=leg.contribution,
        )
        for leg in legs
    ]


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

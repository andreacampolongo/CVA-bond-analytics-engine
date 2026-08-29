"""Debit Valuation Adjustment: the mirror image of CVA, capturing the
bank's own default risk rather than the counterparty's.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from xva_engine.credit_model import SurvivalCurve
from xva_engine.curve_builder import ZeroCurve
from xva_engine.xva._shared import discrete_default_pv


@dataclass(frozen=True)
class DvaLeg:
    """One term of the discrete DVA sum, for a (t_start, t_end] grid step."""

    t_start: float
    t_end: float
    expected_negative_exposure: float  # ENE(t_i), <= 0
    default_prob: float  # Q_own(t_start) - Q_own(t_end)
    discount_factor: float  # DF(t_end)
    lgd: float
    contribution: float  # lgd * (-ENE) * default_prob * discount_factor, >= 0


def dva_breakdown(
    expected_negative_exposure: np.ndarray,
    time_grid: np.ndarray,
    own_survival_curve: SurvivalCurve,
    discount_curve: ZeroCurve,
    own_lgd: float,
) -> list[DvaLeg]:
    """Per-step legs of the discrete DVA formula:

    DVA = LGD_own * sum_i (-ENE(t_i)) * (Q_own(t_{i-1}) - Q_own(t_i)) * DF(t_i)

    Uses the *magnitude* of expected negative exposure (the counterparty's
    claim on the bank, from ``exposure_engine.expected_negative_exposure``)
    and the bank's *own* survival curve (built the same way as the
    counterparty's, via ``credit_model.build_credit_curve``, just with the
    bank's own spread/recovery as ``CreditInputs``).

    DVA reflects the benefit to the bank's shareholders of the bank's own
    default risk: if the bank defaults, it does not fully honor what it
    owes the counterparty. It *adds* to fair value -- opposite sign to CVA
    -- which callers apply via ``mispricing_engine.fair_value``'s
    ``xva_adjustment`` (pass ``cva - dva`` as the net subtraction, or use
    ``xva.suite.compute_xva_suite`` which handles the sign convention).
    """
    magnitude = -np.asarray(expected_negative_exposure, dtype=float)
    legs = discrete_default_pv(magnitude, time_grid, own_survival_curve, discount_curve, own_lgd)
    return [
        DvaLeg(
            t_start=leg.t_start,
            t_end=leg.t_end,
            expected_negative_exposure=-leg.exposure,
            default_prob=leg.default_prob,
            discount_factor=leg.discount_factor,
            lgd=leg.lgd,
            contribution=leg.contribution,
        )
        for leg in legs
    ]


def compute_dva(
    expected_negative_exposure: np.ndarray,
    time_grid: np.ndarray,
    own_survival_curve: SurvivalCurve,
    discount_curve: ZeroCurve,
    own_lgd: float,
) -> float:
    """Discrete DVA formula (see ``dva_breakdown`` for the per-step legs):

    DVA = LGD_own * sum_i (-ENE(t_i)) * (Q_own(t_{i-1}) - Q_own(t_i)) * DF(t_i)
    """
    legs = dva_breakdown(expected_negative_exposure, time_grid, own_survival_curve, discount_curve, own_lgd)
    return sum(leg.contribution for leg in legs)

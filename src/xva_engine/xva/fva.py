"""Funding Valuation Adjustment: the cost (or benefit) of funding an
uncollateralized derivative/bond position at a spread over the risk-free
rate.

Unlike CVA/DVA (a default-probability-weighted sum), funding cost accrues
continuously over time regardless of whether anyone defaults, so this is a
time-accrual formula, not the shared ``xva._shared.discrete_default_pv``
loop.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from xva_engine.curve_builder import ZeroCurve


@dataclass(frozen=True)
class FvaLeg:
    """One term of the discrete FVA sum, for a (t_start, t_end] grid step."""

    t_start: float
    t_end: float
    net_funding_exposure: float  # EE(t_i) + ENE(t_i) = EE(t_i) - |ENE(t_i)|
    funding_spread: float
    discount_factor: float  # DF(t_end)
    year_fraction: float  # t_end - t_start
    contribution: float  # net_funding_exposure * funding_spread * discount_factor * year_fraction


def fva_breakdown(
    expected_exposure: np.ndarray,
    expected_negative_exposure: np.ndarray,
    time_grid: np.ndarray,
    funding_spread: float,
    discount_curve: ZeroCurve,
) -> list[FvaLeg]:
    """Per-step legs of the discrete FVA formula (FCA - FBA combined):

    FVA = sum_i [EE(t_i) - (-ENE(t_i))] * funding_spread * DF(t_i) * (t_i - t_{i-1})

    A positive net funding exposure (EE > |ENE|, the position is mostly an
    asset) costs money to fund at ``funding_spread`` over risk-free; a
    negative net exposure is a funding *benefit* (negative contribution).
    ``funding_spread`` is a single flat annualized spread (decimal, e.g.
    0.005 = 50bps) -- the same "flat first" simplification already used
    for ``CreditInputs.flat_spread``.
    """
    if len(expected_exposure) != len(time_grid) or len(expected_negative_exposure) != len(time_grid):
        raise ValueError("expected_exposure, expected_negative_exposure and time_grid must have the same length")

    legs = []
    for i in range(1, len(time_grid)):
        t_prev, t = float(time_grid[i - 1]), float(time_grid[i])
        net_exposure = float(expected_exposure[i] + expected_negative_exposure[i])
        discount_factor = discount_curve.discount_factor(t)
        year_fraction = t - t_prev
        contribution = net_exposure * funding_spread * discount_factor * year_fraction
        legs.append(
            FvaLeg(
                t_start=t_prev,
                t_end=t,
                net_funding_exposure=net_exposure,
                funding_spread=funding_spread,
                discount_factor=float(discount_factor),
                year_fraction=year_fraction,
                contribution=float(contribution),
            )
        )
    return legs


def compute_fva(
    expected_exposure: np.ndarray,
    expected_negative_exposure: np.ndarray,
    time_grid: np.ndarray,
    funding_spread: float,
    discount_curve: ZeroCurve,
) -> float:
    """Discrete FVA formula (see ``fva_breakdown`` for the per-step legs)."""
    legs = fva_breakdown(expected_exposure, expected_negative_exposure, time_grid, funding_spread, discount_curve)
    return sum(leg.contribution for leg in legs)

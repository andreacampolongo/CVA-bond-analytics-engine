"""Margin Valuation Adjustment: the cost of funding initial margin (IM)
posted over the life of a margined trade.

No real SIMM (ISDA Standard Initial Margin Model) or other regulatory IM
calculation exists in this engine. ``approximate_initial_margin`` is an
explicit, simplified proxy (IM as a flat multiple of expected exposure) --
declared as such, not presented as a regulatory-grade figure. Like FVA,
funding cost accrues continuously over time, so this uses its own
time-accrual loop rather than ``xva._shared.discrete_default_pv``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from xva_engine.curve_builder import ZeroCurve


def approximate_initial_margin(expected_exposure: np.ndarray, multiplier: float = 0.10) -> np.ndarray:
    """Simplified initial-margin proxy: IM(t) = multiplier * EE(t).

    Not a SIMM calculation -- a placeholder until a real IM model exists.
    """
    if multiplier < 0:
        raise ValueError(f"multiplier must be non-negative, got {multiplier}")
    return multiplier * np.asarray(expected_exposure, dtype=float)


@dataclass(frozen=True)
class MvaLeg:
    """One term of the discrete MVA sum, for a (t_start, t_end] grid step."""

    t_start: float
    t_end: float
    initial_margin: float
    funding_spread: float
    discount_factor: float  # DF(t_end)
    year_fraction: float  # t_end - t_start
    contribution: float  # initial_margin * funding_spread * discount_factor * year_fraction


def mva_breakdown(
    initial_margin_profile: np.ndarray,
    time_grid: np.ndarray,
    funding_spread: float,
    discount_curve: ZeroCurve,
) -> list[MvaLeg]:
    """Per-step legs of the discrete MVA formula:

    MVA = sum_i IM(t_i) * funding_spread * DF(t_i) * (t_i - t_{i-1})
    """
    if len(initial_margin_profile) != len(time_grid):
        raise ValueError("initial_margin_profile and time_grid must have the same length")

    legs = []
    for i in range(1, len(time_grid)):
        t_prev, t = float(time_grid[i - 1]), float(time_grid[i])
        im = float(initial_margin_profile[i])
        discount_factor = discount_curve.discount_factor(t)
        year_fraction = t - t_prev
        contribution = im * funding_spread * discount_factor * year_fraction
        legs.append(
            MvaLeg(
                t_start=t_prev,
                t_end=t,
                initial_margin=im,
                funding_spread=funding_spread,
                discount_factor=float(discount_factor),
                year_fraction=year_fraction,
                contribution=float(contribution),
            )
        )
    return legs


def compute_mva(
    initial_margin_profile: np.ndarray,
    time_grid: np.ndarray,
    funding_spread: float,
    discount_curve: ZeroCurve,
) -> float:
    """Discrete MVA formula (see ``mva_breakdown`` for the per-step legs)."""
    legs = mva_breakdown(initial_margin_profile, time_grid, funding_spread, discount_curve)
    return sum(leg.contribution for leg in legs)

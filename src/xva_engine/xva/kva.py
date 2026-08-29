"""Capital Valuation Adjustment: the cost of holding regulatory capital
against a trade over its life.

No real SA-CCR (Standardized Approach for Counterparty Credit Risk) or
other regulatory capital model exists in this engine.
``approximate_regulatory_capital`` is an explicit, simplified proxy
(capital as a flat fraction of expected exposure) -- declared as such, not
a regulatory-grade figure. Like FVA/MVA, the capital cost accrues
continuously over time, so this uses its own time-accrual loop rather
than ``xva._shared.discrete_default_pv``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from xva_engine.curve_builder import ZeroCurve


def approximate_regulatory_capital(expected_exposure: np.ndarray, capital_ratio: float = 0.08) -> np.ndarray:
    """Simplified capital proxy: K(t) = capital_ratio * EE(t) (loosely in
    the spirit of a flat RWA%, e.g. Basel's 8% minimum capital ratio).

    Not an SA-CCR calculation -- a placeholder until a real capital model
    exists.
    """
    if capital_ratio < 0:
        raise ValueError(f"capital_ratio must be non-negative, got {capital_ratio}")
    return capital_ratio * np.asarray(expected_exposure, dtype=float)


@dataclass(frozen=True)
class KvaLeg:
    """One term of the discrete KVA sum, for a (t_start, t_end] grid step."""

    t_start: float
    t_end: float
    capital: float
    hurdle_rate: float
    discount_factor: float  # DF(t_end)
    year_fraction: float  # t_end - t_start
    contribution: float  # capital * hurdle_rate * discount_factor * year_fraction


def kva_breakdown(
    capital_profile: np.ndarray,
    time_grid: np.ndarray,
    hurdle_rate: float,
    discount_curve: ZeroCurve,
) -> list[KvaLeg]:
    """Per-step legs of the discrete KVA formula:

    KVA = sum_i K(t_i) * hurdle_rate * DF(t_i) * (t_i - t_{i-1})

    ``hurdle_rate`` is the cost-of-capital spread in excess of risk-free
    (e.g. target return on equity minus the risk-free rate), not the
    absolute hurdle rate itself.
    """
    if len(capital_profile) != len(time_grid):
        raise ValueError("capital_profile and time_grid must have the same length")

    legs = []
    for i in range(1, len(time_grid)):
        t_prev, t = float(time_grid[i - 1]), float(time_grid[i])
        capital = float(capital_profile[i])
        discount_factor = discount_curve.discount_factor(t)
        year_fraction = t - t_prev
        contribution = capital * hurdle_rate * discount_factor * year_fraction
        legs.append(
            KvaLeg(
                t_start=t_prev,
                t_end=t,
                capital=capital,
                hurdle_rate=hurdle_rate,
                discount_factor=float(discount_factor),
                year_fraction=year_fraction,
                contribution=float(contribution),
            )
        )
    return legs


def compute_kva(
    capital_profile: np.ndarray,
    time_grid: np.ndarray,
    hurdle_rate: float,
    discount_curve: ZeroCurve,
) -> float:
    """Discrete KVA formula (see ``kva_breakdown`` for the per-step legs)."""
    legs = kva_breakdown(capital_profile, time_grid, hurdle_rate, discount_curve)
    return sum(leg.contribution for leg in legs)

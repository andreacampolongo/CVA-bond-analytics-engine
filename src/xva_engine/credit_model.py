"""Credit risk inputs for CVA: convert CDS-equivalent spreads into hazard
rates and a survival curve.

A survival curve is mathematically identical in shape to a discount curve
(``exp(-h(t) * t)`` vs. ``exp(-z(t) * t)``), so ``SurvivalCurve`` reuses
``curve_builder.ZeroCurve``'s log-linear interpolation / flat extrapolation
instead of re-implementing it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from xva_engine.curve_builder import ZeroCurve, discount_factor
from xva_engine.data_interface import CreditInputs


def hazard_rate_from_spread(spread: float, recovery_rate: float) -> float:
    """Approximate flat hazard rate implied by a CDS-equivalent spread:
    h = spread / (1 - recovery_rate)."""
    if recovery_rate >= 1.0:
        raise ValueError(f"recovery_rate must be < 1.0, got {recovery_rate}")
    if spread < 0:
        raise ValueError(f"spread cannot be negative, got {spread}")
    return spread / (1.0 - recovery_rate)


@dataclass(frozen=True)
class SurvivalCurve:
    """Survival curve backed by an average-hazard-rate ``ZeroCurve``."""

    hazard_curve: ZeroCurve
    recovery_rate: float

    def survival_prob(self, t: float) -> float:
        """Q(t) = P(default has not occurred by time t)."""
        return discount_factor(self.hazard_curve, t)

    def default_prob_between(self, t1: float, t2: float) -> float:
        """P(default occurs in (t1, t2]) = Q(t1) - Q(t2)."""
        return self.survival_prob(t1) - self.survival_prob(t2)


def build_credit_curve(credit_inputs: CreditInputs) -> SurvivalCurve:
    """Build a ``SurvivalCurve`` from flat or term-structure CDS spreads.

    A flat spread needs no tenor grid: a single arbitrary node is enough
    because ``ZeroCurve`` flat-extrapolates on both sides of a one-node
    curve, i.e. it returns that one hazard rate for every maturity.
    """
    recovery_rate = credit_inputs.recovery_rate
    if credit_inputs.spreads:
        tenors = sorted(credit_inputs.spreads)
        hazards = [hazard_rate_from_spread(credit_inputs.spreads[t], recovery_rate) for t in tenors]
    else:
        hazards = [hazard_rate_from_spread(credit_inputs.flat_spread, recovery_rate)]
        tenors = [1.0]

    hazard_curve = ZeroCurve(tenors=np.array(tenors, dtype=float), zero_rates=np.array(hazards, dtype=float))
    return SurvivalCurve(hazard_curve=hazard_curve, recovery_rate=recovery_rate)

"""Compare a market price against the model fair value (with or without
XVA) to detect mispricing and suggest a simple trading strategy.
"""

from __future__ import annotations

from dataclasses import dataclass

from xva_engine.bond_pricing import build_cashflow_schedule, price_bond
from xva_engine.curve_builder import ZeroCurve
from xva_engine.data_interface import BondSpec

BUY = "BUY"
SELL_OR_HEDGE = "SELL_OR_HEDGE"
HOLD = "HOLD"


def fair_value(bond: BondSpec, curve: ZeroCurve, xva_adjustment: float = 0.0) -> float:
    """Model fair value = risk-free discounted price minus the net XVA
    adjustment (0.0 if the counterparty/funding/capital frictions are
    ignored). ``xva_adjustment`` is subtracted, so pass a single CVA value,
    or ``xva.suite.XvaSuiteResult.total_adjustment`` -- computed there as
    ``-cva + dva - fva - mva - kva`` -- to net every adjustment in one go."""
    cashflows = build_cashflow_schedule(bond)
    return price_bond(cashflows, curve) - xva_adjustment


@dataclass(frozen=True)
class MispricingResult:
    market_price: float
    fair_value: float
    gap: float  # market_price - fair_value
    gap_pct: float  # gap / fair_value
    signal: str  # BUY, SELL_OR_HEDGE, or HOLD


def detect_mispricing(market_price: float, fair_value: float, threshold_pct: float = 0.01) -> MispricingResult:
    """Flag a mispricing signal when the relative gap exceeds ``threshold_pct``.

    A market price below fair value (negative gap) signals the bond is
    cheap (BUY); above fair value (positive gap) signals it is rich
    (SELL_OR_HEDGE); within the threshold, no actionable signal (HOLD).
    """
    if fair_value <= 0:
        raise ValueError(f"fair_value must be positive, got {fair_value}")
    if threshold_pct < 0:
        raise ValueError(f"threshold_pct cannot be negative, got {threshold_pct}")

    gap = market_price - fair_value
    gap_pct = gap / fair_value

    if gap_pct < -threshold_pct:
        signal = BUY
    elif gap_pct > threshold_pct:
        signal = SELL_OR_HEDGE
    else:
        signal = HOLD

    return MispricingResult(
        market_price=market_price, fair_value=fair_value, gap=gap, gap_pct=gap_pct, signal=signal
    )


def suggest_strategy(result: MispricingResult) -> str:
    """Human-readable strategy suggestion for a ``MispricingResult``."""
    pct = abs(result.gap_pct)
    if result.signal == BUY:
        return (
            f"Market price is {pct:.2%} below model fair value: the bond looks cheap. "
            "Consider a long position, or a basis trade (long bond, buy CDS protection) "
            "if the gap is credit-driven."
        )
    if result.signal == SELL_OR_HEDGE:
        return (
            f"Market price is {pct:.2%} above model fair value: the bond looks rich. "
            "Consider selling, or hedging existing exposure (e.g. buying CDS protection "
            "or reducing duration)."
        )
    return f"Price is within the {pct:.2%} no-action threshold: no clear mispricing signal, hold."

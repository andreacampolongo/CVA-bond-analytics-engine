"""Cash flow schedule construction and bond valuation: deterministic PV
under a ``ZeroCurve``, pathwise PV under a simulated Hull-White short rate,
yield-to-maturity, modified duration and convexity.
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date

import numpy as np
from scipy.optimize import brentq

from cva_engine.curve_builder import ZeroCurve
from cva_engine.data_interface import BondSpec, validate_bond_spec
from cva_engine.rate_model import HullWhiteModel


@dataclass(frozen=True)
class CashFlow:
    time: float  # year fraction from the valuation date
    amount: float


def _add_months(d: date, months: int) -> date:
    total_month = d.month - 1 + months
    year = d.year + total_month // 12
    month = total_month % 12 + 1
    day = min(d.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def year_fraction(d1: date, d2: date, day_count: str) -> float:
    if day_count == "ACT/365":
        return (d2 - d1).days / 365.0
    if day_count == "30/360":
        d1_day = min(d1.day, 30)
        d2_day = min(d2.day, 30) if d1_day == 30 else d2.day
        return ((d2.year - d1.year) * 360 + (d2.month - d1.month) * 30 + (d2_day - d1_day)) / 360.0
    raise ValueError(f"Unsupported day_count convention: {day_count}")


def build_cashflow_schedule(bond: BondSpec, valuation_date: date | None = None) -> list[CashFlow]:
    """Build the coupon + principal cash flow schedule for a bullet bond.

    Coupon dates are generated backward from ``maturity_date`` in steps of
    ``12 / coupon_freq`` months. Only cashflows strictly after
    ``valuation_date`` (default: ``bond.issue_date``) are returned, with
    ``time`` expressed as a year fraction from ``valuation_date``.
    """
    validate_bond_spec(bond)
    valuation_date = valuation_date or bond.issue_date
    months_step = 12 // bond.coupon_freq

    dates: list[date] = []
    d = bond.maturity_date
    while d > bond.issue_date:
        dates.append(d)
        d = _add_months(d, -months_step)
    dates.sort()

    coupon_amount = bond.face_value * bond.coupon_rate / bond.coupon_freq
    cashflows = []
    for cd in dates:
        if cd <= valuation_date:
            continue
        amount = coupon_amount + (bond.face_value if cd == bond.maturity_date else 0.0)
        cashflows.append(CashFlow(time=year_fraction(valuation_date, cd, bond.day_count), amount=amount))
    return cashflows


def price_bond(cashflows: list[CashFlow], curve: ZeroCurve) -> float:
    """Deterministic present value of a cashflow schedule under a zero curve."""
    return float(sum(cf.amount * curve.discount_factor(cf.time) for cf in cashflows))


def price_bond_pathwise(
    cashflows: list[CashFlow], hw_model: HullWhiteModel, t: float, r_t: np.ndarray | float
) -> np.ndarray | float:
    """Present value at simulation time ``t`` of the remaining cashflows,
    discounted with the Hull-White closed-form zero-coupon bond price given
    the short rate ``r_t`` (scalar, or array of values across MC paths).
    """
    future_cfs = [cf for cf in cashflows if cf.time > t]
    if not future_cfs:
        return np.zeros_like(r_t) if isinstance(r_t, np.ndarray) else 0.0
    total = 0.0
    for cf in future_cfs:
        total = total + cf.amount * hw_model.zero_coupon_bond_price(t, cf.time, r_t)
    return total


def bond_yield(price: float, cashflows: list[CashFlow]) -> float:
    """Continuously-compounded yield to maturity implied by ``price``."""

    def objective(z: float) -> float:
        return sum(cf.amount * np.exp(-z * cf.time) for cf in cashflows) - price

    return brentq(objective, -0.5, 2.0, xtol=1e-12)


def duration_convexity(bond: BondSpec, curve: ZeroCurve) -> tuple[float, float]:
    """Modified duration and convexity (continuous-compounding convention),
    computed from the bond's own yield to maturity under ``curve``.
    """
    cashflows = build_cashflow_schedule(bond)
    price = price_bond(cashflows, curve)
    y = bond_yield(price, cashflows)

    weighted_t = sum(cf.amount * np.exp(-y * cf.time) * cf.time for cf in cashflows)
    weighted_t2 = sum(cf.amount * np.exp(-y * cf.time) * cf.time**2 for cf in cashflows)

    duration = weighted_t / price
    convexity = weighted_t2 / price
    return float(duration), float(convexity)

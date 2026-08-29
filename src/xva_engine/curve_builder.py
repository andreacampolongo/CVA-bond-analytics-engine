"""Benchmark yield curve construction: bootstrap a zero-coupon curve from
par yields and expose discount factors / zero rates / instantaneous
forwards for any maturity.

Interpolation is log-linear on discount factors (equivalent to piecewise
constant instantaneous forward rates between nodes), with flat zero-rate
extrapolation beyond the first and last node. This is a standard, simple
scheme adequate for a benchmark risk-free curve.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from xva_engine.data_interface import CurvePoint, validate_curve


@dataclass(frozen=True)
class ZeroCurve:
    """A zero-coupon curve: continuously-compounded zero rates at given tenors."""

    tenors: np.ndarray
    zero_rates: np.ndarray

    def discount_factor(self, t: float) -> float:
        return discount_factor(self, t)

    def zero_rate(self, t: float) -> float:
        return zero_rate(self, t)

    def instantaneous_forward(self, t: float) -> float:
        return instantaneous_forward(self, t)


def zero_rate(curve: ZeroCurve, t: float) -> float:
    """Continuously-compounded zero rate for maturity ``t`` (years).

    Flat-extrapolates beyond the first/last node; log-linearly interpolates
    the discount factor (equivalently, holds the forward rate piecewise
    constant) between nodes.
    """
    tenors, rates = curve.tenors, curve.zero_rates
    if t <= tenors[0]:
        return float(rates[0])
    if t >= tenors[-1]:
        return float(rates[-1])

    i = int(np.searchsorted(tenors, t))  # tenors[i-1] < t <= tenors[i]
    t0, t1 = tenors[i - 1], tenors[i]
    logdf0, logdf1 = -rates[i - 1] * t0, -rates[i] * t1
    logdf_t = logdf0 + (logdf1 - logdf0) * (t - t0) / (t1 - t0)
    return float(-logdf_t / t)


def discount_factor(curve: ZeroCurve, t: float) -> float:
    """Discount factor DF(0, t) = exp(-z(t) * t)."""
    if t <= 0:
        return 1.0
    return float(np.exp(-zero_rate(curve, t) * t))


def instantaneous_forward(curve: ZeroCurve, t: float, h: float = 1e-4) -> float:
    """Instantaneous forward rate f(0, t) = -d/dt ln DF(0, t), via central difference."""
    t = max(t, h)
    df_up = discount_factor(curve, t + h)
    df_down = discount_factor(curve, max(t - h, 1e-8))
    return float(-(np.log(df_up) - np.log(df_down)) / (2 * h))


def bootstrap_zero_curve(par_yields: list[CurvePoint]) -> ZeroCurve:
    """Bootstrap a zero-coupon curve from annually-compounded par yields.

    Each node is a par bond paying an annual coupon equal to its own par
    yield; coupons falling before the node's own tenor are discounted using
    the curve built so far. The new node's zero rate is solved so that the
    *final* interpolation scheme (log-linear on discount factors, see
    ``zero_rate``) reprices its own par bond back to 1.0 exactly -- solved
    via root-finding rather than approximated, so bootstrap and later
    interpolation are always mutually consistent.
    """
    validate_curve(par_yields)
    solved_tenors: list[float] = []
    solved_rates: list[float] = []

    for point in par_yields:
        T, y = point.tenor, point.rate
        coupon_dates = [cd for cd in range(1, int(np.floor(T)) + 1) if cd < T]

        def price_minus_par(z: float, T=T, y=y, coupon_dates=coupon_dates) -> float:
            candidate = ZeroCurve(
                tenors=np.array(solved_tenors + [T]),
                zero_rates=np.array(solved_rates + [z]),
            )
            pv = sum(y * discount_factor(candidate, float(cd)) for cd in coupon_dates)
            pv += (1.0 + y) * discount_factor(candidate, T)
            return pv - 1.0

        if not coupon_dates:
            df_T = (1.0 + y) ** (-T)
            z_T = -np.log(df_T) / T
        else:
            z_T = brentq(price_minus_par, -0.5, 3.0, xtol=1e-14)

        solved_tenors.append(T)
        solved_rates.append(z_T)

    return ZeroCurve(tenors=np.array(solved_tenors), zero_rates=np.array(solved_rates))

"""Plots and a human-readable valuation/strategy summary.

Plot functions return the ``Axes`` they drew on (creating a new figure if
none is passed) rather than calling ``plt.show()``/``savefig()`` themselves,
so callers decide whether to display, save, or embed the figure.
"""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes

from xva_engine.curve_builder import ZeroCurve, zero_rate
from xva_engine.data_interface import BondSpec
from xva_engine.mispricing_engine import MispricingResult


def plot_curve(curve: ZeroCurve, ax: Axes | None = None, n_points: int = 200) -> Axes:
    if ax is None:
        import matplotlib.pyplot as plt

        _, ax = plt.subplots()

    t_max = float(curve.tenors[-1]) * 1.1
    grid = np.linspace(0.01, t_max, n_points)
    rates_pct = [zero_rate(curve, t) * 100 for t in grid]

    ax.plot(grid, rates_pct, label="Zero curve")
    ax.scatter(curve.tenors, curve.zero_rates * 100, color="red", zorder=5, label="Bootstrapped nodes")
    ax.set_xlabel("Maturity (years)")
    ax.set_ylabel("Zero rate (%)")
    ax.set_title("Risk-free zero curve")
    ax.legend()
    return ax


def plot_exposure_profile(time_grid: np.ndarray, expected_exposure: np.ndarray, ax: Axes | None = None) -> Axes:
    if ax is None:
        import matplotlib.pyplot as plt

        _, ax = plt.subplots()

    ax.plot(time_grid, expected_exposure, label="Expected Exposure EE(t)")
    ax.fill_between(time_grid, 0, expected_exposure, alpha=0.2)
    ax.set_xlabel("Time (years)")
    ax.set_ylabel("Exposure")
    ax.set_title("Expected Exposure Profile")
    ax.legend()
    return ax


def plot_valuation_comparison(
    market_price: float, model_price: float, model_price_with_cva: float, ax: Axes | None = None
) -> Axes:
    if ax is None:
        import matplotlib.pyplot as plt

        _, ax = plt.subplots()

    labels = ["Market Price", "Model Price\n(risk-free)", "Model Fair Value\n(with CVA)"]
    values = [market_price, model_price, model_price_with_cva]
    bars = ax.bar(labels, values, color=["tab:blue", "tab:green", "tab:orange"])
    ax.set_ylabel("Price")
    ax.set_title("Valuation Comparison")
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom")
    return ax


def generate_report(
    bond: BondSpec,
    market_price: float,
    model_price: float,
    cva: float,
    mispricing: MispricingResult,
    strategy: str,
    duration: float | None = None,
    convexity: float | None = None,
    dva: float = 0.0,
    fva: float = 0.0,
    mva: float = 0.0,
    kva: float = 0.0,
) -> str:
    """Human-readable text summary of the valuation and strategy signal.

    ``dva``/``fva``/``mva``/``kva`` default to 0.0 so a CVA-only caller
    (e.g. ``examples/run_demo.py``) doesn't need to change; when supplied,
    the total adjustment nets all five the same way
    ``xva.suite.compute_xva_suite`` does: ``cva - dva + fva + mva + kva``.
    """
    total_adjustment = cva - dva + fva + mva + kva
    fair_value_with_xva = model_price - total_adjustment
    lines = [
        "=== XVA Bond Analytics Engine — Valuation Report ===",
        f"Bond: face={bond.face_value:.2f}, coupon={bond.coupon_rate:.2%} "
        f"(freq={bond.coupon_freq}/yr), maturity={bond.maturity_date.isoformat()}",
        "",
        f"Model price (risk-free):      {model_price:10.4f}",
        f"CVA:                          {cva:10.4f}",
        f"DVA:                          {dva:10.4f}",
        f"FVA:                          {fva:10.4f}",
        f"MVA:                          {mva:10.4f}",
        f"KVA:                          {kva:10.4f}",
        f"Model fair value (all-in XVA): {fair_value_with_xva:10.4f}",
        f"Market price:                 {market_price:10.4f}",
    ]
    if duration is not None:
        lines.append(f"Modified duration:            {duration:10.4f}")
    if convexity is not None:
        lines.append(f"Convexity:                    {convexity:10.4f}")
    lines += [
        "",
        f"Mispricing gap: {mispricing.gap:+.4f} ({mispricing.gap_pct:+.2%}) -> signal: {mispricing.signal}",
        f"Strategy: {strategy}",
    ]
    return "\n".join(lines)

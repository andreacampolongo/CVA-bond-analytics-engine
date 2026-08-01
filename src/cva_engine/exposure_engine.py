"""Exposure profile estimation for CVA: reprice the bond along every
simulated Hull-White short-rate path and aggregate to expected exposure.
"""

from __future__ import annotations

import numpy as np

from cva_engine.bond_pricing import build_cashflow_schedule, price_bond_pathwise
from cva_engine.data_interface import BondSpec
from cva_engine.rate_model import HullWhiteModel


def compute_exposure_profile(
    bond: BondSpec, hw_model: HullWhiteModel, rate_paths: np.ndarray, time_grid: np.ndarray
) -> np.ndarray:
    """Pathwise (positive) exposure at every node of ``time_grid``.

    ``rate_paths`` has shape ``(n_paths, len(time_grid))`` as returned by
    ``HullWhiteModel.simulate_paths``. The bond's cashflow schedule is
    anchored at its ``issue_date`` (time 0), matching the curve/model's
    t=0 anchor, so cashflow times line up with ``time_grid`` directly.

    Exposure is ``max(bond value, 0)``: a CVA-relevant claim on the
    counterparty only exists where the position has positive value to the
    bond holder.
    """
    cashflows = build_cashflow_schedule(bond)
    n_paths = rate_paths.shape[0]
    exposure = np.zeros_like(rate_paths)

    for i, t in enumerate(time_grid):
        prices = price_bond_pathwise(cashflows, hw_model, float(t), rate_paths[:, i])
        if not isinstance(prices, np.ndarray):
            prices = np.full(n_paths, prices)
        exposure[:, i] = np.maximum(prices, 0.0)

    return exposure


def expected_exposure(exposure_matrix: np.ndarray) -> np.ndarray:
    """EE(t) = average, across simulated paths, of the (already positive)
    exposure at each time step."""
    return exposure_matrix.mean(axis=0)

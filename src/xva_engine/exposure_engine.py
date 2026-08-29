"""Exposure profile estimation for XVA: reprice the bond along every
simulated Hull-White short-rate path and aggregate to expected (positive)
and expected negative exposure.
"""

from __future__ import annotations

import numpy as np

from xva_engine.bond_pricing import build_cashflow_schedule, price_bond_pathwise
from xva_engine.data_interface import BondSpec
from xva_engine.rate_model import HullWhiteModel


def compute_value_profile(
    bond: BondSpec, hw_model: HullWhiteModel, rate_paths: np.ndarray, time_grid: np.ndarray
) -> np.ndarray:
    """Raw (signable) pathwise bond value at every node of ``time_grid``.

    ``rate_paths`` has shape ``(n_paths, len(time_grid))`` as returned by
    ``HullWhiteModel.simulate_paths``. The bond's cashflow schedule is
    anchored at its ``issue_date`` (time 0), matching the curve/model's
    t=0 anchor, so cashflow times line up with ``time_grid`` directly.

    Values are not clipped here: CVA only cares about the positive side
    (``expected_exposure``) but DVA/FVA also need the negative side
    (``expected_negative_exposure``), so both are derived from this single
    repricing pass rather than repricing twice.
    """
    cashflows = build_cashflow_schedule(bond)
    n_paths = rate_paths.shape[0]
    values = np.zeros_like(rate_paths)

    for i, t in enumerate(time_grid):
        prices = price_bond_pathwise(cashflows, hw_model, float(t), rate_paths[:, i])
        if not isinstance(prices, np.ndarray):
            prices = np.full(n_paths, prices)
        values[:, i] = prices

    return values


def expected_exposure(value_matrix: np.ndarray) -> np.ndarray:
    """EE(t) = average, across simulated paths, of max(value, 0) at each
    time step -- the claim on the counterparty only exists where the
    position has positive value to the bond holder."""
    return np.maximum(value_matrix, 0.0).mean(axis=0)


def expected_negative_exposure(value_matrix: np.ndarray) -> np.ndarray:
    """ENE(t) = average, across simulated paths, of min(value, 0) at each
    time step (<= 0) -- the counterparty's claim on the bond holder, which
    is what drives DVA and the funding-benefit side of FVA."""
    return np.minimum(value_matrix, 0.0).mean(axis=0)

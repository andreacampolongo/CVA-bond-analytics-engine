"""Orchestrator: runs the shared bond repricing/exposure computation once
and derives every XVA from it. This is the single entry point meant for
external callers (e.g. RAH, or a future API layer) that want the whole
XVA suite without wiring the individual modules together themselves --
each of which stays independently importable for callers that only want
one adjustment.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from xva_engine.credit_model import build_credit_curve
from xva_engine.curve_builder import ZeroCurve
from xva_engine.data_interface import BondSpec, CreditInputs
from xva_engine.exposure_engine import compute_value_profile, expected_exposure, expected_negative_exposure
from xva_engine.rate_model import HullWhiteModel
from xva_engine.xva.cva import CvaLeg, cva_breakdown
from xva_engine.xva.dva import DvaLeg, dva_breakdown
from xva_engine.xva.fva import FvaLeg, fva_breakdown
from xva_engine.xva.kva import KvaLeg, approximate_regulatory_capital, kva_breakdown
from xva_engine.xva.mva import MvaLeg, approximate_initial_margin, mva_breakdown


@dataclass(frozen=True)
class XvaSuiteResult:
    time_grid: np.ndarray
    expected_exposure: np.ndarray
    expected_negative_exposure: np.ndarray

    cva: float
    dva: float
    fva: float
    mva: float
    kva: float
    total_adjustment: float  # cva - dva + fva + mva + kva; subtract this from the risk-free value

    cva_legs: list[CvaLeg]
    dva_legs: list[DvaLeg]
    fva_legs: list[FvaLeg]
    mva_legs: list[MvaLeg]
    kva_legs: list[KvaLeg]


def compute_xva_suite(
    bond: BondSpec,
    discount_curve: ZeroCurve,
    hw_model: HullWhiteModel,
    rate_paths: np.ndarray,
    time_grid: np.ndarray,
    counterparty_credit: CreditInputs,
    own_credit: CreditInputs,
    funding_spread: float,
    capital_hurdle_rate: float,
    im_multiplier: float = 0.10,
    capital_ratio: float = 0.08,
) -> XvaSuiteResult:
    """Compute CVA, DVA, FVA, MVA and KVA from one shared simulation.

    ``rate_paths``/``time_grid`` are produced once by the caller (e.g.
    ``hw_model.simulate_paths(...)``) and reused here instead of each
    adjustment resimulating -- the expensive Monte Carlo step happens
    exactly once regardless of how many adjustments are requested.

    ``counterparty_credit``/``own_credit`` are both ``CreditInputs``,
    built into survival curves the same way (``credit_model.build_credit_curve``);
    ``own_credit`` describes the bank's own default risk, used by DVA.
    ``im_multiplier``/``capital_ratio`` control the simplified MVA/KVA
    proxies (see ``xva.mva``/``xva.kva`` docstrings) and default to
    illustrative values.
    """
    value_matrix = compute_value_profile(bond, hw_model, rate_paths, time_grid)
    ee = expected_exposure(value_matrix)
    ene = expected_negative_exposure(value_matrix)

    counterparty_survival = build_credit_curve(counterparty_credit)
    own_survival = build_credit_curve(own_credit)

    cva_legs = cva_breakdown(ee, time_grid, counterparty_survival, discount_curve, 1.0 - counterparty_credit.recovery_rate)
    cva = sum(leg.contribution for leg in cva_legs)

    dva_legs = dva_breakdown(ene, time_grid, own_survival, discount_curve, 1.0 - own_credit.recovery_rate)
    dva = sum(leg.contribution for leg in dva_legs)

    fva_legs = fva_breakdown(ee, ene, time_grid, funding_spread, discount_curve)
    fva = sum(leg.contribution for leg in fva_legs)

    im_profile = approximate_initial_margin(ee, multiplier=im_multiplier)
    mva_legs = mva_breakdown(im_profile, time_grid, funding_spread, discount_curve)
    mva = sum(leg.contribution for leg in mva_legs)

    capital_profile = approximate_regulatory_capital(ee, capital_ratio=capital_ratio)
    kva_legs = kva_breakdown(capital_profile, time_grid, capital_hurdle_rate, discount_curve)
    kva = sum(leg.contribution for leg in kva_legs)

    # Fair value = risk-free value - CVA + DVA - FVA - MVA - KVA, so the
    # single amount to *subtract* from the risk-free value (matching
    # mispricing_engine.fair_value's xva_adjustment convention) is the
    # negation of that: CVA - DVA + FVA + MVA + KVA.
    total_adjustment = cva - dva + fva + mva + kva

    return XvaSuiteResult(
        time_grid=time_grid,
        expected_exposure=ee,
        expected_negative_exposure=ene,
        cva=cva,
        dva=dva,
        fva=fva,
        mva=mva,
        kva=kva,
        total_adjustment=total_adjustment,
        cva_legs=cva_legs,
        dva_legs=dva_legs,
        fva_legs=fva_legs,
        mva_legs=mva_legs,
        kva_legs=kva_legs,
    )

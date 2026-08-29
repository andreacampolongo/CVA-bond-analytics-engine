"""End-to-end demo: curve -> Hull-White simulation -> exposure -> CVA ->
mispricing detection -> report + plots.

Run with:  python examples/run_demo.py
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe; plots are saved to files, not shown
import matplotlib.pyplot as plt

from xva_engine.bond_pricing import build_cashflow_schedule, duration_convexity, price_bond
from xva_engine.credit_model import build_credit_curve
from xva_engine.curve_builder import bootstrap_zero_curve
from xva_engine.data_interface import BondSpec, CreditInputs, load_curve_from_csv
from xva_engine.exposure_engine import compute_value_profile, expected_exposure
from xva_engine.mispricing_engine import detect_mispricing, fair_value, suggest_strategy
from xva_engine.rate_model import HullWhiteModel
from xva_engine.reporting import (
    generate_report,
    plot_curve,
    plot_exposure_profile,
    plot_valuation_comparison,
)
from xva_engine.xva.cva import compute_cva

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"

# Manual Hull-White parameters for this demo. See rate_model.HullWhiteModel
# .from_market_calibration for the calibration hook to replace these before
# the engine is used beyond illustrative purposes.
HW_MEAN_REVERSION = 0.10
HW_VOLATILITY = 0.01
N_MC_PATHS = 5000
STEPS_PER_YEAR = 4


def load_bond_spec(bond_json: dict) -> BondSpec:
    return BondSpec(
        face_value=bond_json["face_value"],
        coupon_rate=bond_json["coupon_rate"],
        coupon_freq=bond_json["coupon_freq"],
        issue_date=date.fromisoformat(bond_json["issue_date"]),
        maturity_date=date.fromisoformat(bond_json["maturity_date"]),
        day_count=bond_json.get("day_count", "ACT/365"),
    )


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    # 1. Risk-free curve
    par_yields = load_curve_from_csv(DATA_DIR / "sample_curve.csv")
    curve = bootstrap_zero_curve(par_yields)

    # 2. Bond and market data
    bond_json = json.loads((DATA_DIR / "sample_bond.json").read_text())
    bond = load_bond_spec(bond_json)
    market_price = bond_json["market_price"]

    # 3. Deterministic risk-free price, duration/convexity
    cashflows = build_cashflow_schedule(bond)
    model_price = price_bond(cashflows, curve)
    duration, convexity = duration_convexity(bond, curve)

    # 4. Hull-White short-rate simulation and pathwise exposure profile
    hw_model = HullWhiteModel.from_manual_params(curve, a=HW_MEAN_REVERSION, sigma=HW_VOLATILITY)
    maturity_years = cashflows[-1].time
    n_steps = max(int(maturity_years * STEPS_PER_YEAR), 1)
    time_grid, rate_paths = hw_model.simulate_paths(
        n_paths=N_MC_PATHS, n_steps=n_steps, T=maturity_years, seed=42
    )
    exposure = compute_value_profile(bond, hw_model, rate_paths, time_grid)
    ee = expected_exposure(exposure)

    # 5. Credit curve and CVA
    credit_inputs = CreditInputs(
        recovery_rate=bond_json["recovery_rate"],
        spreads={float(k): v for k, v in bond_json["credit_spreads"].items()},
    )
    survival_curve = build_credit_curve(credit_inputs)
    lgd = 1.0 - credit_inputs.recovery_rate
    cva = compute_cva(ee, time_grid, survival_curve, curve, lgd)

    # 6. Mispricing detection vs. the CVA-adjusted fair value
    fv_with_cva = fair_value(bond, curve, xva_adjustment=cva)
    mispricing = detect_mispricing(market_price, fv_with_cva, threshold_pct=0.01)
    strategy = suggest_strategy(mispricing)

    # 7. Report + plots
    report = generate_report(
        bond, market_price, model_price, cva, mispricing, strategy, duration, convexity
    )
    print(report)

    plot_curve(curve)
    plt.savefig(OUTPUT_DIR / "zero_curve.png", dpi=120, bbox_inches="tight")
    plt.close()

    plot_exposure_profile(time_grid, ee)
    plt.savefig(OUTPUT_DIR / "expected_exposure.png", dpi=120, bbox_inches="tight")
    plt.close()

    plot_valuation_comparison(market_price, model_price, fv_with_cva)
    plt.savefig(OUTPUT_DIR / "valuation_comparison.png", dpi=120, bbox_inches="tight")
    plt.close()

    print(f"\nPlots saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

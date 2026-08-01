# CVA Bond Analytics Engine

A modular Python engine that detects bond mispricing by combining benchmark
curve construction, stochastic interest-rate simulation, pathwise bond
valuation, counterparty credit risk adjustment (CVA), and strategy
suggestion based on valuation gaps.

Recent market events (e.g. CDS spreads widening faster than the
corresponding bond price moves) show how credit risk can diverge from bond
valuations, creating mispricing opportunities. This engine replicates the
analytical workflow buy-side risk teams use to evaluate such situations:

```
par yields ──▶ curve_builder ──▶ ZeroCurve
                                     │
                                     ▼
                               rate_model (Hull-White)
                                     │
                          simulated short-rate paths
                                     │
                                     ▼
bond_spec ──▶ bond_pricing ──▶ exposure_engine ──▶ EE(t)
                                                      │
credit_spreads ──▶ credit_model ──▶ SurvivalCurve      │
                                     └────────▶ cva_module ──▶ CVA
                                                              │
market_price ──────────────────────▶ mispricing_engine ◀─────┘
                                            │
                                            ▼
                                    signal + strategy + report
```

## Module overview

| Module | Responsibility |
|---|---|
| `data_interface.py` | `BondSpec`, `CurvePoint`, `CreditInputs` dataclasses; load curves from dict/CSV; validation. `fetch_live_curve` documents the contract for a future live-data integration. |
| `curve_builder.py` | Bootstrap a zero-coupon curve from par yields; discount factors, zero rates, instantaneous forwards. |
| `rate_model.py` | One-factor Hull-White short-rate model calibrated to the initial curve; Monte Carlo path simulation; closed-form zero-coupon bond pricing. |
| `bond_pricing.py` | Cashflow schedule construction; deterministic and pathwise PV; yield to maturity; modified duration/convexity. |
| `credit_model.py` | CDS-spread-to-hazard-rate conversion; survival curve. |
| `exposure_engine.py` | Pathwise repricing along simulated paths; expected exposure profile EE(t). |
| `cva_module.py` | Discrete CVA formula from EE(t), survival curve and discount curve. |
| `mispricing_engine.py` | Compare market price to model fair value (with/without CVA); BUY/SELL/HOLD signal and strategy text. |
| `reporting.py` | Curve/exposure/valuation plots and a human-readable report. |

## Design notes / known simplifications (v1)

- **Data**: curves and credit spreads are supplied manually (dict/CSV), not
  fetched live. `data_interface.fetch_live_curve` defines the contract a
  future integration (e.g. FRED Treasury yields) must satisfy so no
  downstream module would need to change.
- **Hull-White calibration**: mean reversion `a` and volatility `sigma` are
  manual inputs (`HullWhiteModel.from_manual_params`). Calibrating them to
  market cap/swaption prices (`HullWhiteModel.from_market_calibration`) is
  a documented but unimplemented extension point, required before using
  this engine beyond a demo.
- **Credit model**: hazard rates are approximated from CDS-equivalent
  spreads as `h = spread / (1 - recovery_rate)`.

## Quickstart

```bash
python -m venv .venv
./.venv/Scripts/pip install -e ".[dev]"   # Windows
# source .venv/bin/activate && pip install -e ".[dev]"  # macOS/Linux

# run the test suite
./.venv/Scripts/python -m pytest

# run the end-to-end demo (prints a report, saves plots to examples/output/)
./.venv/Scripts/python examples/run_demo.py
```

## Example usage

```python
from datetime import date
from cva_engine.data_interface import BondSpec, CreditInputs, load_curve_from_dict
from cva_engine.curve_builder import bootstrap_zero_curve
from cva_engine.rate_model import HullWhiteModel
from cva_engine.bond_pricing import build_cashflow_schedule, price_bond
from cva_engine.credit_model import build_credit_curve
from cva_engine.exposure_engine import compute_exposure_profile, expected_exposure
from cva_engine.cva_module import compute_cva
from cva_engine.mispricing_engine import fair_value, detect_mispricing, suggest_strategy

curve = bootstrap_zero_curve(load_curve_from_dict({1: 0.03, 5: 0.038, 10: 0.042}))

bond = BondSpec(100.0, 0.045, 2, date(2023, 1, 15), date(2033, 1, 15))
cashflows = build_cashflow_schedule(bond)
model_price = price_bond(cashflows, curve)

hw = HullWhiteModel.from_manual_params(curve, a=0.1, sigma=0.01)
time_grid, paths = hw.simulate_paths(n_paths=5000, n_steps=40, T=cashflows[-1].time, seed=42)
ee = expected_exposure(compute_exposure_profile(bond, hw, paths, time_grid))

survival = build_credit_curve(CreditInputs(recovery_rate=0.4, flat_spread=0.02))
cva = compute_cva(ee, time_grid, survival, curve, lgd=0.6)

fv = fair_value(bond, curve, cva=cva)
result = detect_mispricing(market_price=94.5, fair_value=fv)
print(suggest_strategy(result))
```

## Testing

Unit tests live in `tests/`, one file per module, covering: curve bootstrap
round-trip consistency, Hull-White Monte Carlo mean matching the forward
curve and exact reproduction of the input curve at t=0, bond pricing against
hand-computed cases, survival-curve monotonicity, a hand-verified CVA
calculation, and mispricing signal logic.

```bash
./.venv/Scripts/python -m pytest -q
```

## Roadmap

- Live data integration (`data_interface.fetch_live_curve`)
- Hull-White calibration from cap/swaption prices
  (`rate_model.HullWhiteModel.from_market_calibration`)
- CVA sensitivities (IR01, CS01) via bump-and-reprice
- Front-end / dashboard on top of this backend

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
./.venv/Scripts/pip install -e ".[dev,app]"   # Windows
# source .venv/bin/activate && pip install -e ".[dev,app]"  # macOS/Linux

# run the test suite
./.venv/Scripts/python -m pytest

# run the end-to-end demo (prints a report, saves plots to examples/output/)
./.venv/Scripts/python examples/run_demo.py

# launch the Streamlit dashboard
./.venv/Scripts/streamlit run app/Home.py
```

## Front-end (Streamlit)

`app/` is a single-page Streamlit dashboard (`app/Home.py`) on top of the
backend above, with no duplicated financial logic — every tab calls straight
into `cva_engine.*`. Navigation is a top nav bar built from native
`st.tabs()` (CSS-styled), not the default left sidebar, and the visual
system (dark navy palette, KPI cards, status pills, Plotly chart styling) is
ported from an earlier project's dashboard for a consistent, professional
buy-side look:

| Tab | What it does |
|---|---|
| Overview | Description and a pipeline-status readout (Bond Input / Benchmark Curve / Simulation, plus the final classification once available). |
| Bond Input | Issuer, coupon, maturity, frequency, face value, market price, credit spread/rating; "Validate Bond" runs `data_interface.validate_bond_spec`. |
| Benchmark Curve | Risk-free (bundled `data/sample_curve.csv`), issuer (falls back to risk-free — no live source yet), or a custom CSV upload; "Build Curve" runs `curve_builder.bootstrap_zero_curve`. |
| Simulation Settings | Hull-White `a`/`sigma`, Monte Carlo path count, time step; "Run Simulation" runs the full pricing → exposure → CVA → mispricing pipeline. |
| Results Dashboard | Curve comparison, valuation (fair value with/without CVA vs. market price), expected exposure profile, a per-time-step CVA breakdown (`cva_module.cva_breakdown`), and the strategy suggestion. |

A "↺ Reset" button in the top bar clears all session state back to
defaults. Two spec items aren't implemented in the backend yet and are
handled transparently in the UI rather than faked: selecting "Issuer curve"
shows a fallback notice (needs `data_interface.fetch_live_curve`), and
selecting "CIR-style"/"Simple short-rate model" shows a fallback notice
(only Hull-White is implemented).

Charts on the dashboard use Plotly (`app/charts.py`), styled independently
from the backend's own `reporting.py` (which stays on matplotlib for the
static `examples/run_demo.py` CLI output) — the two are presentation-layer
choices for different consumers, not duplicated logic.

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
calculation, and mispricing signal logic. `tests/test_app_smoke.py` uses
`streamlit.testing.v1.AppTest` to drive the full Streamlit flow (Bond Input →
Benchmark Curve → Simulation Settings → Results Dashboard) headlessly.

```bash
./.venv/Scripts/python -m pytest -q
```

## Roadmap

- Live data integration (`data_interface.fetch_live_curve`)
- Hull-White calibration from cap/swaption prices
  (`rate_model.HullWhiteModel.from_market_calibration`)
- CVA sensitivities (IR01, CS01) via bump-and-reprice
- Front-end / dashboard on top of this backend

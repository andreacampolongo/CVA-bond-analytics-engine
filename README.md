# XVA Engine

A modular Python engine that prices a bond's full XVA suite (CVA, DVA, FVA,
MVA, KVA) and detects mispricing by combining benchmark curve construction,
stochastic interest-rate simulation, pathwise bond valuation, and strategy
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
bond_spec ──▶ bond_pricing ──▶ exposure_engine ──▶ EE(t) / ENE(t)
                                                      │
credit_spreads ──▶ credit_model ──▶ SurvivalCurve      │
                                     └────────▶ xva/suite ──▶ CVA/DVA/FVA/MVA/KVA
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
| `credit_model.py` | CDS-spread-to-hazard-rate conversion; survival curve (reused for both the counterparty's and the bank's own credit). |
| `exposure_engine.py` | Pathwise repricing along simulated paths; `expected_exposure` (EE(t)) and `expected_negative_exposure` (ENE(t)). |
| `xva/cva.py` | Discrete CVA formula from EE(t), counterparty survival curve and discount curve. |
| `xva/dva.py` | Discrete DVA formula from ENE(t) and the bank's *own* survival curve — the mirror of CVA. |
| `xva/fva.py` | Funding cost/benefit on net (EE − \|ENE\|) exposure at a flat funding spread. |
| `xva/mva.py` | Funding cost of a simplified initial-margin proxy (flat multiple of EE(t) — not a real SIMM model). |
| `xva/kva.py` | Cost of a simplified regulatory-capital proxy (flat fraction of EE(t) — not a real SA-CCR model). |
| `xva/suite.py` | Orchestrator: runs the shared simulation once and returns all five adjustments — the single entry point for external callers. |
| `mispricing_engine.py` | Compare market price to model fair value (net of any XVA adjustment); BUY/SELL/HOLD signal and strategy text. |
| `reporting.py` | Curve/exposure/valuation plots and a human-readable report. |

Every `xva/*.py` module stays independently importable (e.g.
`from xva_engine.xva.dva import compute_dva`) for a caller that only wants
one adjustment; `xva/suite.py` is there for a caller (or a future API layer)
that wants the whole suite computed together off one Monte Carlo run.

## Design notes / known simplifications

- **Data**: curves and credit spreads are supplied manually (dict/CSV), not
  fetched live. `data_interface.fetch_live_curve` defines the contract a
  future integration (e.g. FRED or US Treasury Treasury yields) must satisfy
  so no downstream module would need to change.
- **Hull-White calibration**: mean reversion `a` and volatility `sigma` are
  manual inputs (`HullWhiteModel.from_manual_params`). Calibrating them to
  market cap/swaption prices (`HullWhiteModel.from_market_calibration`) is
  a documented but unimplemented extension point, required before using
  this engine beyond a demo.
- **Credit model**: hazard rates are approximated from CDS-equivalent
  spreads as `h = spread / (1 - recovery_rate)`.
- **MVA/KVA proxies**: no real SIMM (initial margin) or SA-CCR (regulatory
  capital) model exists. `xva.mva.approximate_initial_margin` and
  `xva.kva.approximate_regulatory_capital` are explicit, simplified
  proxies (flat multiples of EE(t)), documented as such rather than
  presented as regulatory-grade figures.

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
into `xva_engine.*`. Navigation is a top nav bar built from native
`st.tabs()` (CSS-styled), not the default left sidebar, and the visual
system (dark navy palette, KPI cards, status pills, Plotly chart styling) is
ported from an earlier project's dashboard for a consistent, professional
buy-side look:

| Tab | What it does |
|---|---|
| Overview | Description and a pipeline-status readout (Bond Input / Benchmark Curve / Simulation, plus the final classification once available). |
| Bond Input | Issuer, coupon, maturity, frequency, face value, market price, credit spread/rating, and — in "Advanced settings" — the bank's own recovery rate/spread (for DVA); "Validate Bond" runs `data_interface.validate_bond_spec`. |
| Benchmark Curve | Risk-free (bundled `data/sample_curve.csv`), issuer (falls back to risk-free — no live source yet), or a custom CSV upload; "Build Curve" runs `curve_builder.bootstrap_zero_curve`. |
| Simulation Settings | Hull-White `a`/`sigma`, Monte Carlo path count, time step, funding spread, capital hurdle rate, and (in an advanced expander) the MVA/KVA proxy assumptions; "Run Simulation" calls `xva.suite.compute_xva_suite` for the full pricing → exposure → XVA → mispricing pipeline. |
| Results Dashboard | Curve comparison, valuation (all-in fair value vs. market price), EE(t)/ENE(t) exposure profile, an XVA breakdown (KPI row, a components bar chart, and a per-time-step detail table for each of CVA/DVA/FVA/MVA/KVA), and the strategy suggestion. |

The full suite is wired end-to-end in the dashboard now (CVA, DVA, FVA, MVA, KVA all shown), reusing `xva.suite.compute_xva_suite` directly rather than re-deriving any of the five adjustments in the UI layer.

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

Single adjustment (CVA only), same shape as before:

```python
from datetime import date
from xva_engine.data_interface import BondSpec, CreditInputs, load_curve_from_dict
from xva_engine.curve_builder import bootstrap_zero_curve
from xva_engine.rate_model import HullWhiteModel
from xva_engine.bond_pricing import build_cashflow_schedule, price_bond
from xva_engine.credit_model import build_credit_curve
from xva_engine.exposure_engine import compute_value_profile, expected_exposure
from xva_engine.xva.cva import compute_cva
from xva_engine.mispricing_engine import fair_value, detect_mispricing, suggest_strategy

curve = bootstrap_zero_curve(load_curve_from_dict({1: 0.03, 5: 0.038, 10: 0.042}))

bond = BondSpec(100.0, 0.045, 2, date(2023, 1, 15), date(2033, 1, 15))
cashflows = build_cashflow_schedule(bond)
model_price = price_bond(cashflows, curve)

hw = HullWhiteModel.from_manual_params(curve, a=0.1, sigma=0.01)
time_grid, paths = hw.simulate_paths(n_paths=5000, n_steps=40, T=cashflows[-1].time, seed=42)
ee = expected_exposure(compute_value_profile(bond, hw, paths, time_grid))

survival = build_credit_curve(CreditInputs(recovery_rate=0.4, flat_spread=0.02))
cva = compute_cva(ee, time_grid, survival, curve, lgd=0.6)

fv = fair_value(bond, curve, xva_adjustment=cva)
result = detect_mispricing(market_price=94.5, fair_value=fv)
print(suggest_strategy(result))
```

Full XVA suite in one call:

```python
from xva_engine.xva.suite import compute_xva_suite

result = compute_xva_suite(
    bond, curve, hw, paths, time_grid,
    counterparty_credit=CreditInputs(recovery_rate=0.4, flat_spread=0.02),
    own_credit=CreditInputs(recovery_rate=0.45, flat_spread=0.008),
    funding_spread=0.005,
    capital_hurdle_rate=0.08,
)
print(result.cva, result.dva, result.fva, result.mva, result.kva, result.total_adjustment)
fv = fair_value(bond, curve, xva_adjustment=result.total_adjustment)
```

## Testing

Unit tests live in `tests/`, one file per module, covering: curve bootstrap
round-trip consistency, Hull-White Monte Carlo mean matching the forward
curve and exact reproduction of the input curve at t=0, bond pricing against
hand-computed cases, survival-curve monotonicity, hand-verified CVA/DVA/FVA/
MVA/KVA calculations (`test_xva_*.py`), suite-level consistency
(`test_xva_suite.py`), and mispricing signal logic. `tests/test_app_smoke.py`
uses `streamlit.testing.v1.AppTest` to drive the full Streamlit flow (Bond
Input → Benchmark Curve → Simulation Settings → Results Dashboard)
headlessly.

```bash
./.venv/Scripts/python -m pytest -q
```

## Roadmap

- Live data integration (`data_interface.fetch_live_curve`)
- Hull-White calibration from cap/swaption prices
  (`rate_model.HullWhiteModel.from_market_calibration`)
- Real IM/capital models to replace the MVA/KVA proxies (SIMM, SA-CCR)
- XVA sensitivities (IR01, CS01) via bump-and-reprice
- A FastAPI service wrapping `xva.suite.compute_xva_suite` as a versioned,
  authenticated HTTP API, so this engine is pluggable into other
  products (e.g. RAH) as a standalone dependency rather than a library
  import

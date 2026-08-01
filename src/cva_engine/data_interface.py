"""Input validation and data loading for the CVA engine.

v1 loads curves and credit inputs from in-memory dicts/lists or from CSV
files. ``fetch_live_curve`` documents the contract a future live-data
integration (e.g. FRED Treasury yields) must satisfy, so downstream modules
never need to change when that integration is added.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path


@dataclass(frozen=True)
class BondSpec:
    """Static description of a fixed-rate bullet bond."""

    face_value: float
    coupon_rate: float  # annual coupon rate, e.g. 0.05 for 5%
    coupon_freq: int  # coupon payments per year (1, 2, 4, 12)
    issue_date: date
    maturity_date: date
    day_count: str = "ACT/365"


@dataclass(frozen=True)
class CurvePoint:
    """A single (tenor, rate) node of a yield curve.

    ``tenor`` is expressed in years. ``rate`` is an annually-compounded par
    yield (e.g. 0.045 for 4.5%); ``curve_builder.bootstrap_zero_curve``
    converts these into continuously-compounded zero rates.
    """

    tenor: float
    rate: float


@dataclass(frozen=True)
class CreditInputs:
    """Inputs used to build a counterparty's survival curve.

    Either supply ``flat_spread`` (a single CDS-equivalent spread applied to
    all tenors) or ``spreads`` (a term structure keyed by tenor in years).
    Spreads are in decimal form (0.02 == 200bps).
    """

    recovery_rate: float = 0.4
    flat_spread: float | None = None
    spreads: dict[float, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.flat_spread is None and not self.spreads:
            raise ValueError("Provide either flat_spread or a spreads term structure")


def validate_bond_spec(spec: BondSpec) -> None:
    """Raise ``ValueError`` if the bond spec is internally inconsistent."""
    if spec.face_value <= 0:
        raise ValueError(f"face_value must be positive, got {spec.face_value}")
    if spec.coupon_rate < 0:
        raise ValueError(f"coupon_rate cannot be negative, got {spec.coupon_rate}")
    if spec.coupon_freq not in (1, 2, 4, 12):
        raise ValueError(f"coupon_freq must be one of 1, 2, 4, 12, got {spec.coupon_freq}")
    if spec.maturity_date <= spec.issue_date:
        raise ValueError("maturity_date must be after issue_date")
    if spec.day_count not in ("ACT/365", "30/360"):
        raise ValueError(f"Unsupported day_count convention: {spec.day_count}")


def validate_curve(points: list[CurvePoint]) -> None:
    """Raise ``ValueError`` if curve nodes are malformed, unsorted, or duplicated."""
    if not points:
        raise ValueError("Curve must contain at least one point")
    tenors = [p.tenor for p in points]
    if any(t <= 0 for t in tenors):
        raise ValueError("All curve tenors must be positive")
    if len(set(tenors)) != len(tenors):
        raise ValueError("Curve tenors must be unique")
    if tenors != sorted(tenors):
        raise ValueError("Curve points must be sorted by ascending tenor")
    for p in points:
        if not (-1.0 < p.rate < 1.0):
            raise ValueError(f"Implausible rate {p.rate} at tenor {p.tenor}")


def load_curve_from_dict(data: dict[float, float] | list[tuple[float, float]]) -> list[CurvePoint]:
    """Build a sorted list of ``CurvePoint`` from a mapping or list of (tenor, rate) pairs."""
    items = data.items() if isinstance(data, dict) else data
    points = [CurvePoint(tenor=float(t), rate=float(r)) for t, r in items]
    points.sort(key=lambda p: p.tenor)
    validate_curve(points)
    return points


def load_curve_from_csv(path: str | Path) -> list[CurvePoint]:
    """Load a curve from a CSV file with ``tenor,rate`` columns (header required)."""
    path = Path(path)
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or {"tenor", "rate"} - set(reader.fieldnames):
            raise ValueError("CSV must have 'tenor' and 'rate' columns")
        rows = [(float(row["tenor"]), float(row["rate"])) for row in reader]
    points = [CurvePoint(tenor=t, rate=r) for t, r in sorted(rows)]
    validate_curve(points)
    return points


def fetch_live_curve(source: str, api_key: str | None = None, **kwargs) -> list[CurvePoint]:
    """Fetch a live risk-free curve from an external provider.

    Not implemented in v1 (data is manual/file-based). This signature is the
    contract a future integration must fulfil so callers of
    ``curve_builder.bootstrap_zero_curve`` never have to change:

    - ``source`` identifies the provider, e.g. ``"FRED"`` or ``"treasury.gov"``.
    - ``api_key`` is the provider credential, when required (never hard-code it).
    - Returns a sorted ``list[CurvePoint]`` identical in shape to
      ``load_curve_from_dict``/``load_curve_from_csv``, so it can be passed
      straight into ``bootstrap_zero_curve`` without any adapter code.
    """
    raise NotImplementedError(
        f"Live data fetch from {source!r} is not implemented yet; "
        "use load_curve_from_dict/load_curve_from_csv for now."
    )

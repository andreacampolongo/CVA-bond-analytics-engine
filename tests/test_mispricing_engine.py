from datetime import date

import pytest

from xva_engine.bond_pricing import build_cashflow_schedule, price_bond
from xva_engine.curve_builder import bootstrap_zero_curve
from xva_engine.data_interface import BondSpec, load_curve_from_dict
from xva_engine.mispricing_engine import (
    BUY,
    HOLD,
    SELL_OR_HEDGE,
    detect_mispricing,
    fair_value,
    suggest_strategy,
)


@pytest.fixture
def curve():
    par_yields = load_curve_from_dict({1: 0.03, 2: 0.032, 5: 0.038, 10: 0.042})
    return bootstrap_zero_curve(par_yields)


@pytest.fixture
def bond():
    return BondSpec(
        face_value=100.0,
        coupon_rate=0.04,
        coupon_freq=2,
        issue_date=date(2024, 1, 1),
        maturity_date=date(2029, 1, 1),
        day_count="ACT/365",
    )


def test_fair_value_without_cva_matches_price_bond(curve, bond):
    fv = fair_value(bond, curve)
    assert fv == pytest.approx(price_bond(build_cashflow_schedule(bond), curve))


def test_fair_value_with_cva_reduces_price(curve, bond):
    fv_no_cva = fair_value(bond, curve)
    fv_with_cva = fair_value(bond, curve, xva_adjustment=1.5)
    assert fv_with_cva == pytest.approx(fv_no_cva - 1.5)


def test_detect_mispricing_signals():
    assert detect_mispricing(90.0, 100.0, threshold_pct=0.01).signal == BUY
    assert detect_mispricing(110.0, 100.0, threshold_pct=0.01).signal == SELL_OR_HEDGE
    assert detect_mispricing(100.3, 100.0, threshold_pct=0.01).signal == HOLD


def test_detect_mispricing_gap_and_gap_pct():
    result = detect_mispricing(95.0, 100.0)
    assert result.gap == pytest.approx(-5.0)
    assert result.gap_pct == pytest.approx(-0.05)


def test_detect_mispricing_rejects_nonpositive_fair_value():
    with pytest.raises(ValueError):
        detect_mispricing(100.0, 0.0)


def test_suggest_strategy_mentions_direction():
    buy_result = detect_mispricing(90.0, 100.0)
    sell_result = detect_mispricing(110.0, 100.0)
    hold_result = detect_mispricing(100.2, 100.0)

    assert "cheap" in suggest_strategy(buy_result).lower()
    assert "rich" in suggest_strategy(sell_result).lower()
    assert "hold" in suggest_strategy(hold_result).lower()

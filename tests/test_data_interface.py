from datetime import date

import pytest

from xva_engine.data_interface import (
    BondSpec,
    CreditInputs,
    CurvePoint,
    fetch_live_curve,
    load_curve_from_csv,
    load_curve_from_dict,
    validate_bond_spec,
    validate_curve,
)


def make_bond(**overrides) -> BondSpec:
    defaults = dict(
        face_value=100.0,
        coupon_rate=0.05,
        coupon_freq=2,
        issue_date=date(2024, 1, 1),
        maturity_date=date(2029, 1, 1),
        day_count="ACT/365",
    )
    defaults.update(overrides)
    return BondSpec(**defaults)


def test_validate_bond_spec_accepts_valid_bond():
    validate_bond_spec(make_bond())  # should not raise


@pytest.mark.parametrize(
    "overrides",
    [
        dict(face_value=0),
        dict(coupon_rate=-0.01),
        dict(coupon_freq=3),
        dict(maturity_date=date(2023, 1, 1)),
        dict(day_count="ACT/ACT"),
    ],
)
def test_validate_bond_spec_rejects_invalid_bond(overrides):
    with pytest.raises(ValueError):
        validate_bond_spec(make_bond(**overrides))


def test_load_curve_from_dict_sorts_and_validates():
    points = load_curve_from_dict({5.0: 0.04, 1.0: 0.03, 2.0: 0.035})
    assert points == [
        CurvePoint(1.0, 0.03),
        CurvePoint(2.0, 0.035),
        CurvePoint(5.0, 0.04),
    ]


def test_load_curve_from_dict_rejects_duplicate_tenors():
    with pytest.raises(ValueError):
        load_curve_from_dict([(1.0, 0.03), (1.0, 0.04)])


def test_load_curve_from_dict_rejects_nonpositive_tenor():
    with pytest.raises(ValueError):
        load_curve_from_dict({0.0: 0.03})


def test_validate_curve_rejects_empty_list():
    with pytest.raises(ValueError):
        validate_curve([])


def test_load_curve_from_csv(tmp_path):
    csv_path = tmp_path / "curve.csv"
    csv_path.write_text("tenor,rate\n1,0.03\n5,0.04\n10,0.045\n")
    points = load_curve_from_csv(csv_path)
    assert [p.tenor for p in points] == [1.0, 5.0, 10.0]
    assert points[-1].rate == 0.045


def test_load_curve_from_csv_requires_expected_columns(tmp_path):
    csv_path = tmp_path / "bad.csv"
    csv_path.write_text("maturity,yield\n1,0.03\n")
    with pytest.raises(ValueError):
        load_curve_from_csv(csv_path)


def test_credit_inputs_requires_spread_source():
    with pytest.raises(ValueError):
        CreditInputs(recovery_rate=0.4)
    CreditInputs(recovery_rate=0.4, flat_spread=0.02)  # should not raise
    CreditInputs(recovery_rate=0.4, spreads={1.0: 0.01, 5.0: 0.02})  # should not raise


def test_fetch_live_curve_not_implemented():
    with pytest.raises(NotImplementedError):
        fetch_live_curve("FRED")

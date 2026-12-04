from __future__ import annotations

import pytest

from src.assumptions import load_default_assumption_registry
from src.audit.trace import TraceCollector
from src.engine.acquisition import compute_acquisition_costs
from src.models import FinancingInput, PropertyInput


def _make_prop(**overrides) -> PropertyInput:
    base = PropertyInput(
        pincode="411045",
        locality_name="Baner/Balewadi",
        pune_zone="West",
        jurisdiction="PMC",
        bhk="2_BHK",
        property_status="ready_resale",
        buyer_ownership="sole_male",
        agreement_value_inr=10_000_000.0,
        carpet_area_sqft=900.0,
        expected_sba_sqft=1200.0,
        rr_rate_primary_sqft=8_000.0,
        monthly_rent_inr=28_000.0,
        brokerage_enabled=True,
    )
    for k, v in overrides.items():
        setattr(base, k, v)
    return base


def test_stamp_duty_base_uses_max_of_agreement_and_rr_value() -> None:
    reg = load_default_assumption_registry()
    fin = FinancingInput()
    prop_rr_higher = _make_prop(agreement_value_inr=6_000_000.0, carpet_area_sqft=1000.0, rr_rate_primary_sqft=8_000.0)
    acq = compute_acquisition_costs(prop_rr_higher, fin, assumptions=reg)
    assert acq.rr_market_value == pytest.approx(8_000_000.0)
    assert acq.stamp_duty_base == pytest.approx(8_000_000.0)


def test_registration_fee_cap_and_all_in_sum() -> None:
    reg = load_default_assumption_registry()
    fin = FinancingInput(interiors_and_misc_inr=400_000.0)
    prop = _make_prop(agreement_value_inr=10_000_000.0)
    trace = TraceCollector()
    acq = compute_acquisition_costs(prop, fin, assumptions=reg, trace=trace)

    assert acq.registration_fee_inr == pytest.approx(30_000.0)
    expected_total = (
        acq.agreement_value_inr
        + acq.stamp_duty_inr
        + acq.registration_fee_inr
        + acq.gst_inr
        + acq.buy_brokerage_inr
        + acq.interiors_and_misc_inr
    )
    assert acq.all_in_acquisition_cost == pytest.approx(expected_total)
    assert len(trace.by_output("all_in_acquisition_cost_inr")) == 1


def test_gst_applies_only_to_under_construction() -> None:
    reg = load_default_assumption_registry()
    fin = FinancingInput()
    resale = compute_acquisition_costs(_make_prop(property_status="ready_resale"), fin, assumptions=reg)
    uc = compute_acquisition_costs(_make_prop(property_status="under_construction"), fin, assumptions=reg)
    assert resale.gst_inr == 0.0
    assert uc.gst_inr > 0.0
    assert uc.gst_rate == pytest.approx(0.05)


def test_tds_flag_triggers_at_or_above_50l_and_excluded_from_all_in_cost() -> None:
    reg = load_default_assumption_registry()
    fin = FinancingInput()
    below = compute_acquisition_costs(_make_prop(agreement_value_inr=4_800_000.0, carpet_area_sqft=500.0), fin, assumptions=reg)
    above = compute_acquisition_costs(_make_prop(agreement_value_inr=5_200_000.0, carpet_area_sqft=500.0), fin, assumptions=reg)
    assert below.tds_applicable is False and below.tds_amount_inr == 0.0
    assert above.tds_applicable is True and above.tds_amount_inr == pytest.approx(52_000.0)
    assert above.all_in_acquisition_cost == pytest.approx(
        above.agreement_value_inr + above.stamp_duty_inr + above.registration_fee_inr + above.gst_inr + above.buy_brokerage_inr
    )

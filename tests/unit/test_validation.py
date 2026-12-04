from __future__ import annotations

import pytest

from src.models import FinancingInput, InvestorProfile, PropertyInput
from src.validation import (
    ValidationIssue,
    has_blocking_errors,
    validate_all,
    validate_financing_input,
    validate_investor_profile,
    validate_property_input,
)


def _valid_profile() -> InvestorProfile:
    return InvestorProfile(
        net_monthly_income_inr=250_000.0,
        existing_monthly_emis_inr=20_000.0,
        monthly_living_expenses_inr=60_000.0,
        total_liquid_savings_inr=5_000_000.0,
        marginal_tax_slab_pct=0.30,
        tax_regime="new",
    )


def _valid_property() -> PropertyInput:
    return PropertyInput(
        pincode="411045",
        locality_name="Baner/Balewadi",
        pune_zone="West_IT_Corridor",
        jurisdiction="PMC",
        bhk="2_BHK",
        property_status="ready_resale",
        agreement_value_inr=12_000_000.0,
        carpet_area_sqft=900.0,
        expected_sba_sqft=1200.0,
        rr_rate_primary_sqft=7500.0,
        monthly_rent_inr=30_000.0,
        appreciation_rate=0.08,
    )


def _valid_financing() -> FinancingInput:
    return FinancingInput(
        desired_ltv_pct=0.75,
        home_loan_interest_rate_pct=0.085,
        loan_tenure_years=20,
        holding_period_years=10,
    )


def test_valid_inputs_produce_no_blocking_errors() -> None:
    issues = validate_all(_valid_profile(), _valid_property(), _valid_financing())
    assert not has_blocking_errors(issues)


@pytest.mark.parametrize(
    ("field_name", "bad_val"),
    [
        ("agreement_value_inr", 0.0),
        ("carpet_area_sqft", -10.0),
        ("monthly_rent_inr", -100.0),
        ("rr_rate_primary_sqft", -1.0),
    ],
)
def test_property_blocking_errors(field_name: str, bad_val: float) -> None:
    prop = _valid_property()
    setattr(prop, field_name, bad_val)
    issues = validate_property_input(prop)
    assert any(i.severity == "error" and i.field == field_name for i in issues)


@pytest.mark.parametrize(
    ("field_name", "bad_val"),
    [
        ("home_loan_interest_rate_pct", 0.30),
        ("loan_tenure_years", 0),
        ("holding_period_years", 0),
        ("desired_ltv_pct", 1.2),
    ],
)
def test_financing_blocking_errors(field_name: str, bad_val: float) -> None:
    fin = _valid_financing()
    setattr(fin, field_name, bad_val)
    issues = validate_financing_input(fin)
    assert any(i.severity == "error" and i.field == field_name for i in issues)


def test_investor_blocking_errors() -> None:
    inv = _valid_profile()
    inv.net_monthly_income_inr = -5000.0
    inv.existing_monthly_emis_inr = -1.0
    issues = validate_investor_profile(inv)
    assert len([i for i in issues if i.severity == "error"]) >= 2


def test_warnings_trigger_for_suspicious_inputs_without_blocking() -> None:
    inv = _valid_profile()
    inv.total_liquid_savings_inr = 3_500_000.0  # >85% consumed + FOIR check
    inv.net_monthly_income_inr = 120_000.0

    prop = _valid_property()
    prop.monthly_rent_inr = 10_000.0  # 1.0% yield (< 1.5%)
    prop.appreciation_rate = 0.14  # > 12%
    prop.rr_rate_primary_sqft = 3000.0  # > 3x RR value
    prop.property_status = "under_construction"
    prop.avg_uc_delay_months = 0.0

    fin = _valid_financing()
    fin.holding_period_years = 2

    issues = validate_all(inv, prop, fin)
    assert not has_blocking_errors(issues)
    warnings_text = " | ".join(i.message for i in issues if i.severity == "warning")
    assert "Weak rental yield" in warnings_text
    assert "High appreciation assumption" in warnings_text
    assert "High premium to RR value" in warnings_text
    assert "Delay risk may be understated" in warnings_text
    assert "Friction costs may dominate" in warnings_text
    assert "Borrowing stress risk" in warnings_text
    assert "High concentration risk" in warnings_text

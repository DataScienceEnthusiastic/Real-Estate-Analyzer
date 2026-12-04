from __future__ import annotations

import pytest

from src.assumptions import load_default_assumption_registry
from src.engine.acquisition import compute_acquisition_costs
from src.engine.debt import (
    build_amortization_schedule,
    calculate_monthly_emi,
    compute_loan_breakdown,
    compute_rbi_max_ltv,
)
from src.models import FinancingInput, PropertyInput


def test_emi_formula_known_example() -> None:
    # 10L loan @ 12% p.a. (1%/mo) for 1 year -> 88,848.79/mo
    emi = calculate_monthly_emi(principal=1_000_000.0, annual_rate=0.12, tenure_years=1)
    assert emi == pytest.approx(88_848.79, abs=0.05)


def test_emi_zero_interest_case() -> None:
    emi = calculate_monthly_emi(principal=1_200_000.0, annual_rate=0.0, tenure_years=1)
    assert emi == pytest.approx(100_000.0, abs=1e-6)


def test_loan_balance_decreases_and_reaches_zero_at_tenure_end() -> None:
    monthly, annual, _, _, rem_h = build_amortization_schedule(
        loan_amount=5_000_000.0,
        annual_rate=0.085,
        tenure_years=20,
        holding_period_years=20,
    )
    assert len(monthly) == 240
    assert monthly[0]["closing_balance"] < 5_000_000.0
    assert monthly[119]["closing_balance"] < monthly[0]["closing_balance"]
    assert rem_h == pytest.approx(0.0, abs=1.0)


def test_rbi_ltv_cap_is_enforced_in_loan_breakdown() -> None:
    reg = load_default_assumption_registry()
    prop = PropertyInput(
        pincode="411045",
        locality_name="Baner/Balewadi",
        pune_zone="West",
        jurisdiction="PMC",
        bhk="2_BHK",
        agreement_value_inr=10_000_000.0,
        carpet_area_sqft=900.0,
        expected_sba_sqft=1200.0,
    )
    fin = FinancingInput(desired_ltv_pct=0.90)  # Above 75% RBI ceiling for > 75L ticket
    acq = compute_acquisition_costs(prop, fin, assumptions=reg)
    loan = compute_loan_breakdown(acq, fin, prop, assumptions=reg)
    assert compute_rbi_max_ltv(10_000_000.0, assumptions=reg) == pytest.approx(0.75)
    assert loan.effective_ltv == pytest.approx(0.75)
    assert loan.loan_amount == pytest.approx(7_500_000.0)

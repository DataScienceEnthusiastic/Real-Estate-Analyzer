from __future__ import annotations

import pytest

from src.assumptions import load_default_assumption_registry
from src.audit.trace import TraceCollector
from src.engine.acquisition import compute_acquisition_costs
from src.engine.debt import compute_loan_breakdown
from src.engine.operations import (
    compute_operating_cash_flows,
    estimate_annual_property_tax,
    estimate_monthly_maintenance,
)
from src.models import FinancingInput, InvestorProfile, PropertyInput


def test_maintenance_and_property_tax_helpers_use_registry_and_trace() -> None:
    reg = load_default_assumption_registry()
    trace = TraceCollector()
    maint = estimate_monthly_maintenance(1200.0, assumptions=reg, trace=trace)
    ptax = estimate_annual_property_tax(8_000_000.0, assumptions=reg, trace=trace)
    assert maint == pytest.approx(4_800.0)
    assert ptax == pytest.approx(20_000.0)
    assert len(trace.by_output("monthly_maintenance_inr")) == 1
    assert any("proxy" in w.lower() for w in trace.by_output("annual_property_tax_inr")[0].warnings)


def test_operating_cash_flows_vacancy_and_escalation() -> None:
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
        monthly_rent_inr=30_000.0,
        appreciation_rate=0.07,
    )
    fin = FinancingInput(
        holding_period_years=3,
        desired_ltv_pct=0.70,
        annual_rent_escalation_pct=0.05,
        monthly_society_maintenance_inr=4_800.0,
        annual_property_tax_inr=20_000.0,
    )
    inv = InvestorProfile(250_000.0, 60_000.0, 0.0, 5_000_000.0)
    acq = compute_acquisition_costs(prop, fin, assumptions=reg)
    loan = compute_loan_breakdown(acq, fin, prop, assumptions=reg)
    cfs = compute_operating_cash_flows(
        prop, fin, inv, acq, loan,
        scenario_vacancy_months=1.0,
        scenario_appreciation_rate=0.07,
        assumptions=reg,
    )
    assert len(cfs) == 3
    assert cfs[0].gross_annual_rent == pytest.approx(360_000.0)
    assert cfs[0].vacancy_loss == pytest.approx(30_000.0)
    assert cfs[1].gross_annual_rent == pytest.approx(360_000.0 * 1.05)

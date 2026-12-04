"""Baseline regression tests capturing pre-refactor engine outputs.

Do NOT alter these golden assertions when modularising or refactoring.
Any intentional formula change in later phases must document why in docs/refactor_findings.md.
"""
from __future__ import annotations

from dataclasses import replace
import pytest

from src.data_loader import get_property_market_defaults, load_macro_constants
from src.decision_gates import evaluate_master_verdict
from src.finance_engine import run_full_underwriting_matrix
from src.models import FinancingInput, InvestorProfile


def test_baseline_ready_to_move_resale_baner():
    """Case 1: Ready-to-move resale property (Baner/Balewadi 2 BHK, New Regime)."""
    macro = load_macro_constants()
    prop = get_property_market_defaults("411045", "Baner/Balewadi", "2_BHK")
    fin = FinancingInput(
        holding_period_years=10,
        desired_ltv_pct=0.75,
        monthly_society_maintenance_inr=round(prop.expected_sba_sqft * 4.0),
        annual_property_tax_inr=round(prop.carpet_area_sqft * prop.rr_rate_primary_sqft * 0.0025),
        capex_and_turnover_reserve_pct=0.05,
        loan_origination_and_motd_pct=0.0035,
        mean_revert_appreciation_after_yr5=True,
    )
    inv = InvestorProfile(250_000.0, 75_000.0, 0.0, 6_000_000.0, marginal_tax_slab_pct=0.30, tax_regime="new")

    mat = run_full_underwriting_matrix(prop, fin, inv, macro)
    verdict = evaluate_master_verdict(inv, prop, fin, mat)
    b = mat.base
    y1 = b.annual_cash_flows[0]

    assert b.acquisition.all_in_acquisition_cost == pytest.approx(14603004.60, rel=1e-6)
    assert b.acquisition.stamp_duty_inr == pytest.approx(937860.00, rel=1e-6)
    assert b.acquisition.registration_fee_inr == pytest.approx(30000.00, rel=1e-6)
    assert b.acquisition.gst_inr == pytest.approx(0.0, abs=1e-6)
    assert b.acquisition.tds_applicable is True
    assert b.acquisition.tds_amount_inr == pytest.approx(133980.00, rel=1e-6)
    assert b.loan.loan_amount == pytest.approx(10048500.00, rel=1e-6)
    assert b.loan.monthly_emi == pytest.approx(80950.0321, rel=1e-6)
    assert b.loan.monthly_pre_emi == pytest.approx(0.0, abs=1e-6)
    assert b.loan.required_upfront_cash == pytest.approx(4589674.35, rel=1e-6)
    assert y1.noi == pytest.approx(280640.00, rel=1e-6)
    assert y1.tax_impact == pytest.approx(0.0, abs=1e-6)
    assert y1.net_cash_flow == pytest.approx(-690760.3846, rel=1e-6)
    assert b.exit.net_exit_proceeds == pytest.approx(20508336.3263, rel=1e-6)
    assert b.equity_irr_pct == pytest.approx(9.026643, rel=1e-5)
    assert b.npv_inr == pytest.approx(4013324.3575, rel=1e-6)
    assert b.fd_benchmark.terminal_wealth_post_tax == pytest.approx(14474214.9767, rel=1e-6)
    assert b.nifty_benchmark.terminal_wealth_post_tax == pytest.approx(26013916.0917, rel=1e-6)
    assert verdict.status == "CAUTION"


def test_baseline_under_construction_with_gst_and_pre_emi():
    """Case 2: Under-construction property with GST and pre-EMI drawdown (Wakad 2 BHK, Old Regime)."""
    macro = load_macro_constants()
    prop = replace(
        get_property_market_defaults("411057", "Wakad", "2_BHK"),
        property_status="under_construction",
        expected_possession_months=24,
        brokerage_enabled=False,
    )
    fin = FinancingInput(
        holding_period_years=10,
        desired_ltv_pct=0.75,
        monthly_society_maintenance_inr=round(prop.expected_sba_sqft * 4.0),
        annual_property_tax_inr=round(prop.carpet_area_sqft * prop.rr_rate_primary_sqft * 0.0025),
    )
    inv = InvestorProfile(250_000.0, 75_000.0, 0.0, 6_000_000.0, marginal_tax_slab_pct=0.30, tax_regime="old")

    mat = run_full_underwriting_matrix(prop, fin, inv, macro)
    verdict = evaluate_master_verdict(inv, prop, fin, mat)
    b = mat.base
    y1 = b.annual_cash_flows[0]

    assert b.acquisition.all_in_acquisition_cost == pytest.approx(11392680.00, rel=1e-6)
    assert b.acquisition.stamp_duty_inr == pytest.approx(710167.50, rel=1e-6)
    assert b.acquisition.gst_inr == pytest.approx(507262.50, rel=1e-6)
    assert b.loan.loan_amount == pytest.approx(7608937.50, rel=1e-6)
    assert b.loan.monthly_emi == pytest.approx(61297.0826, rel=1e-6)
    # Updated in Phase 5.1: switched from flat 55% average drawdown heuristic to staged tranche schedule
    # (`default_construction_disbursement_schedule`: 10% m0, 15% m6, 20% m12, 25% m18, 20% m24, 10% m30).
    assert b.loan.monthly_pre_emi == pytest.approx(24372.3779, rel=1e-6)
    assert b.loan.required_upfront_cash == pytest.approx(3783742.50, rel=1e-6)
    assert y1.noi == pytest.approx(-15390.00, rel=1e-6)
    assert y1.net_cash_flow == pytest.approx(-115257.3047, rel=1e-6)
    assert b.exit.net_exit_proceeds == pytest.approx(13598067.1399, rel=1e-6)
    assert b.equity_irr_pct == pytest.approx(8.501072, rel=1e-5)
    assert b.npv_inr == pytest.approx(2498355.2783, rel=1e-6)
    assert verdict.status == "CAUTION"


def test_baseline_high_value_above_tds_threshold():
    """Case 3: High-value property above INR 50L TDS threshold (Deccan/Erandwane 3 BHK, 10% surcharge)."""
    macro = load_macro_constants()
    prop = get_property_market_defaults("411004", "Deccan/Erandwane", "3_BHK")
    fin = FinancingInput(
        holding_period_years=10,
        desired_ltv_pct=0.75,
        monthly_society_maintenance_inr=round(prop.expected_sba_sqft * 4.0),
        annual_property_tax_inr=round(prop.carpet_area_sqft * prop.rr_rate_primary_sqft * 0.0025),
    )
    inv = InvestorProfile(
        600_000.0,
        120_000.0,
        0.0,
        18_000_000.0,
        marginal_tax_slab_pct=0.30,
        tax_regime="new",
        surcharge_rate_pct=0.10,
    )

    mat = run_full_underwriting_matrix(prop, fin, inv, macro)
    verdict = evaluate_master_verdict(inv, prop, fin, mat)
    b = mat.base
    y1 = b.annual_cash_flows[0]

    assert b.acquisition.all_in_acquisition_cost == pytest.approx(34052005.145, rel=1e-6)
    assert b.acquisition.stamp_duty_inr == pytest.approx(2189519.50, rel=1e-6)
    assert b.acquisition.tds_applicable is True
    assert b.acquisition.tds_amount_inr == pytest.approx(312788.50, rel=1e-6)
    assert b.loan.loan_amount == pytest.approx(23459137.50, rel=1e-6)
    assert b.loan.monthly_emi == pytest.approx(188985.2150, rel=1e-6)
    assert b.loan.required_upfront_cash == pytest.approx(10592867.645, rel=1e-6)
    assert y1.noi == pytest.approx(523915.00, rel=1e-6)
    assert y1.net_cash_flow == pytest.approx(-1743907.5796, rel=1e-6)
    assert b.exit.net_exit_proceeds == pytest.approx(40667319.1109, rel=1e-6)
    assert b.equity_irr_pct == pytest.approx(6.087345, rel=1e-5)
    assert b.npv_inr == pytest.approx(3773380.5178, rel=1e-6)
    assert verdict.status == "CAUTION"

from __future__ import annotations

import time
import numpy as np
import pytest

from src.assumptions import load_default_assumption_registry
from src.audit.trace import TraceCollector
from src.engine.acquisition import compute_acquisition_costs
from src.engine.batch_runner import run_monte_carlo_batch
from src.engine.debt import compute_rbi_max_ltv
from src.engine.underwriting import run_scenario_underwriting
from src.models import BatchUnderwritingResult, FinancingInput, InvestorProfile, PropertyInput
from src.validation import has_blocking_errors, validate_property_input


def _base_investor(tax_regime: str = "new") -> InvestorProfile:
    return InvestorProfile(
        net_monthly_income_inr=300_000.0,
        monthly_living_expenses_inr=70_000.0,
        existing_monthly_emis_inr=0.0,
        total_liquid_savings_inr=8_000_000.0,
        marginal_tax_slab_pct=0.30,
        tax_regime=tax_regime,
    )


def _base_property(**overrides) -> PropertyInput:
    prop = PropertyInput(
        pincode="411045",
        locality_name="Baner/Balewadi",
        pune_zone="West",
        jurisdiction="PMC",
        bhk="2_BHK",
        use_case="investment_rental",
        property_status="ready_resale",
        buyer_ownership="sole_female",
        agreement_value_inr=10_000_000.0,
        carpet_area_sqft=900.0,
        expected_sba_sqft=1200.0,
        monthly_rent_inr=32_000.0,
        appreciation_rate=0.075,
        rr_rate_primary_sqft=7500.0,
        expected_possession_months=24,
    )
    for k, v in overrides.items():
        setattr(prop, k, v)
    return prop


def test_commercial_shop_statutory_and_debt_branching() -> None:
    reg = load_default_assumption_registry()
    trace = TraceCollector()
    prop = _base_property(
        asset_class="commercial_shop",
        property_status="under_construction",
        buyer_ownership="sole_female",
        monthly_rent_inr=80_000.0,
    )
    fin = FinancingInput(desired_ltv_pct=0.80)

    acq = compute_acquisition_costs(prop, fin, assumptions=reg, trace=trace)
    # 7% PMC urban male rate with ZERO female rebate for commercial property
    assert acq.effective_stamp_duty_pct == pytest.approx(0.07)
    assert acq.gst_rate == pytest.approx(0.12)
    assert acq.gst_inr == pytest.approx(1_200_000.0)
    sd_traces = trace.by_output("stamp_duty_inr")
    assert any("female stamp-duty rebate" in w for w in sd_traces[0].warnings)

    ltv_trace = TraceCollector()
    max_ltv = compute_rbi_max_ltv(10_000_000.0, assumptions=reg, trace=ltv_trace, asset_class="commercial_shop")
    assert max_ltv == pytest.approx(0.65)
    assert any("commercial" in w.lower() for w in ltv_trace.by_output("rbi_max_ltv_pct")[0].warnings)


def test_na_plot_statutory_operations_tax_and_validation() -> None:
    reg = load_default_assumption_registry()
    prop = _base_property(
        asset_class="na_plot",
        property_status="under_construction",
        buyer_ownership="sole_female",
        expected_sba_sqft=0.0,
        monthly_rent_inr=0.0,
    )
    fin = FinancingInput(desired_ltv_pct=0.80, holding_period_years=5, annual_property_tax_inr=12_000.0)
    inv = _base_investor(tax_regime="old")

    # Validation allows 0 SBA & 0 rent for NA plots without weak-yield warning
    issues = validate_property_input(prop)
    assert not has_blocking_errors(issues)
    assert not any("Weak rental yield" in i.message for i in issues)

    res = run_scenario_underwriting(prop, fin, inv, scenario_appreciation_rate=0.08, scenario_vacancy_months=2.0, scenario_loan_rate=0.09, scenario_exit_discount_pct=0.0, assumptions=reg)
    assert res.acquisition.effective_stamp_duty_pct == pytest.approx(0.07)
    assert res.acquisition.gst_inr == 0.0
    assert res.loan.rbi_max_ltv == pytest.approx(0.70)
    assert res.loan.effective_ltv == pytest.approx(0.70)
    assert all(cf.gross_annual_rent == 0.0 and cf.tax_impact == 0.0 for cf in res.annual_cash_flows)
    assert any("NA plot" in w for w in res.tax_warnings)


def test_independent_house_land_appreciation_vs_structure_depreciation() -> None:
    reg = load_default_assumption_registry()
    prop = _base_property(
        asset_class="independent_house",
        buyer_ownership="sole_female",
        agreement_value_inr=20_000_000.0,
        land_value_share_pct=0.60,
        structure_depreciation_pct=0.03,
        sell_brokerage_enabled=False,
    )
    fin = FinancingInput(holding_period_years=5, desired_ltv_pct=0.0, annual_property_tax_inr=0.0)
    inv = _base_investor()

    res = run_scenario_underwriting(prop, fin, inv, scenario_appreciation_rate=0.08, scenario_vacancy_months=0.0, scenario_loan_rate=0.085, scenario_exit_discount_pct=0.0, assumptions=reg)
    expected_terminal = (20_000_000.0 * 0.60 * (1.08 ** 5)) + (20_000_000.0 * 0.40 * (0.97 ** 5))
    assert res.acquisition.effective_stamp_duty_pct == pytest.approx(0.06)
    assert res.exit.terminal_gross_value == pytest.approx(expected_terminal, rel=1e-6)
    # Mark-to-market terminal net equity in Year 5 must match ExitValuation consistently
    assert res.annual_cash_flows[-1].net_realizable_equity == pytest.approx(res.exit.net_exit_proceeds, rel=1e-6)


def test_validation_rejects_invalid_multi_asset_fields_and_raises_commercial_yield_cap() -> None:
    bad_asset = _base_property(asset_class="crypto_reit")
    assert any(i.field == "asset_class" and i.severity == "error" for i in validate_property_input(bad_asset))

    bad_share = _base_property(land_value_share_pct=1.2)
    assert any(i.field == "land_value_share_pct" and i.severity == "error" for i in validate_property_input(bad_share))

    bad_depr = _base_property(structure_depreciation_pct=0.25)
    assert any(i.field == "structure_depreciation_pct" and i.severity == "error" for i in validate_property_input(bad_depr))

    # 10% gross yield warns on residential, passes cleanly on commercial_shop (< 12%)
    res_high_yield = _base_property(asset_class="residential_flat", agreement_value_inr=10_000_000.0, monthly_rent_inr=85_000.0)
    comm_high_yield = _base_property(asset_class="commercial_shop", agreement_value_inr=10_000_000.0, monthly_rent_inr=85_000.0)
    assert any("unrealistic" in i.message for i in validate_property_input(res_high_yield))
    assert not any("unrealistic" in i.message for i in validate_property_input(comm_high_yield))


@pytest.mark.parametrize(
    ("asset_class", "prop_status", "tax_regime", "mean_revert", "use_case"),
    [
        ("residential_flat", "ready_resale", "new", False, "investment_rental"),
        ("residential_flat", "under_construction", "old", True, "investment_rental"),
        ("residential_flat", "ready_resale", "old", False, "self_use"),
        ("commercial_shop", "under_construction", "new", False, "investment_rental"),
        ("na_plot", "ready_resale", "old", False, "investment_rental"),
        ("independent_house", "ready_resale", "new", True, "investment_rental"),
    ],
)
def test_batch_runner_matches_scalar_engine_across_asset_classes_and_regimes(
    asset_class: str,
    prop_status: str,
    tax_regime: str,
    mean_revert: bool,
    use_case: str,
) -> None:
    reg = load_default_assumption_registry()
    prop = _base_property(
        asset_class=asset_class,
        property_status=prop_status,
        use_case=use_case,
        land_value_share_pct=0.65 if asset_class == "independent_house" else 0.0,
        structure_depreciation_pct=0.025 if asset_class == "independent_house" else 0.0,
        monthly_rent_inr=0.0 if asset_class == "na_plot" else 34_000.0,
        expected_possession_months=18,
    )
    fin = FinancingInput(
        desired_ltv_pct=0.75,
        home_loan_interest_rate_pct=0.085,
        loan_tenure_years=20,
        holding_period_years=7,
        annual_rent_escalation_pct=0.05,
        monthly_society_maintenance_inr=4_500.0,
        annual_property_tax_inr=18_000.0,
        mean_revert_appreciation_after_yr5=mean_revert,
        annual_prepayment_inr=100_000.0,
    )
    inv = _base_investor(tax_regime=tax_regime)

    appr = np.array([0.04, 0.08, 0.11])
    vac = np.array([2.5, 1.0, 0.5])
    rates = np.array([0.095, 0.082, 0.0])  # Includes zero-interest path edge case!
    discs = np.array([0.08, 0.02, 0.0])
    delays = np.array([6, 0, 12])
    rent_esc = np.array([0.03, 0.05, 0.07])
    entry_mult = np.array([1.05, 1.0, 0.92])
    rent_mult = np.array([0.90, 1.0, 1.15])

    batch = run_monte_carlo_batch(
        property_input=prop,
        financing_input=fin,
        investor=inv,
        appreciation_rates=appr,
        vacancy_months=vac,
        loan_rates=rates,
        exit_discounts=discs,
        uc_delay_months=delays,
        rent_escalation_rates=rent_esc,
        entry_price_multipliers=entry_mult,
        rent_multipliers=rent_mult,
        assumptions=reg,
    )
    assert isinstance(batch, BatchUnderwritingResult)
    assert batch.n_paths == 3

    for i in range(3):
        prop_i = _base_property(
            asset_class=asset_class,
            property_status=prop_status,
            use_case=use_case,
            land_value_share_pct=0.65 if asset_class == "independent_house" else 0.0,
            structure_depreciation_pct=0.025 if asset_class == "independent_house" else 0.0,
            agreement_value_inr=prop.agreement_value_inr * entry_mult[i],
            monthly_rent_inr=(0.0 if asset_class == "na_plot" else 34_000.0) * rent_mult[i],
            expected_possession_months=18,
        )
        fin_i = FinancingInput(
            desired_ltv_pct=0.75,
            home_loan_interest_rate_pct=rates[i],
            loan_tenure_years=20,
            holding_period_years=7,
            annual_rent_escalation_pct=rent_esc[i],
            monthly_society_maintenance_inr=4_500.0,
            annual_property_tax_inr=18_000.0,
            mean_revert_appreciation_after_yr5=mean_revert,
            annual_prepayment_inr=100_000.0,
        )
        scalar = run_scenario_underwriting(
            property_input=prop_i,
            financing_input=fin_i,
            investor=inv,
            scenario_appreciation_rate=float(appr[i]),
            scenario_vacancy_months=float(vac[i]),
            scenario_loan_rate=float(rates[i]),
            scenario_exit_discount_pct=float(discs[i]),
            scenario_uc_delay_months=int(delays[i]),
            assumptions=reg,
        )
        assert batch.all_in_acquisition_cost_inr[i] == pytest.approx(scalar.acquisition.all_in_acquisition_cost, rel=1e-6)
        assert batch.required_upfront_cash_inr[i] == pytest.approx(scalar.loan.required_upfront_cash, rel=1e-6)
        assert batch.terminal_net_equity_inr[i] == pytest.approx(scalar.exit.net_exit_proceeds, rel=1e-5)
        assert batch.fd_terminal_wealth_inr[i] == pytest.approx(scalar.fd_benchmark.terminal_wealth_post_tax, rel=1e-5)
        assert batch.nifty_terminal_wealth_inr[i] == pytest.approx(scalar.nifty_benchmark.terminal_wealth_post_tax, rel=1e-5)
        assert batch.npv_inr[i] == pytest.approx(scalar.npv_inr, rel=1e-5)

        # Verify min_cash_buffer_inr matches scalar post-purchase liquid reserve trough
        running_buf = inv.total_liquid_savings_inr - scalar.loan.required_upfront_cash
        expected_min_buf = running_buf
        for cf_yr in scalar.annual_cash_flows:
            running_buf += cf_yr.net_cash_flow
            expected_min_buf = min(expected_min_buf, running_buf)
        assert batch.min_cash_buffer_inr[i] == pytest.approx(expected_min_buf, rel=1e-5)

        # Verify Year-3 forced exit recovery ratio against scalar Year-3 cash flows & net realizable equity
        inv_3yr = scalar.loan.required_upfront_cash + sum(max(0.0, -c.net_cash_flow) for c in scalar.annual_cash_flows[:3])
        rec_3yr = scalar.annual_cash_flows[2].net_realizable_equity
        expected_yr3_ratio = rec_3yr / inv_3yr if inv_3yr > 0 else 0.0
        assert batch.yr3_capital_recovery_ratio[i] == pytest.approx(expected_yr3_ratio, rel=1e-5)

        if scalar.equity_irr_pct is None:
            assert np.isnan(batch.equity_irr_pct[i])
        else:
            assert batch.equity_irr_pct[i] == pytest.approx(scalar.equity_irr_pct, abs=1e-3)


def test_batch_runner_handles_empty_length_and_runs_fast_for_2000_paths() -> None:
    reg = load_default_assumption_registry()
    prop = _base_property()
    fin = FinancingInput(holding_period_years=10)
    inv = _base_investor()

    empty = run_monte_carlo_batch(prop, fin, inv, np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), assumptions=reg)
    assert empty.n_paths == 0 and len(empty.equity_irr_pct) == 0

    with pytest.raises(ValueError, match="length 2"):
        run_monte_carlo_batch(prop, fin, inv, np.array([0.07, 0.08]), np.array([1.0]), np.array([0.08, 0.09]), np.array([0.0, 0.0]), np.array([0, 0]), assumptions=reg)

    rng = np.random.default_rng(42)
    n = 2000
    t0 = time.perf_counter()
    res = run_monte_carlo_batch(
        prop,
        fin,
        inv,
        appreciation_rates=rng.normal(0.075, 0.025, n),
        vacancy_months=np.clip(rng.normal(1.2, 0.7, n), 0.0, 12.0),
        loan_rates=np.clip(rng.normal(0.085, 0.01, n), 0.05, 0.14),
        exit_discounts=np.clip(rng.normal(0.03, 0.03, n), 0.0, 0.25),
        uc_delay_months=np.zeros(n),
        assumptions=reg,
    )
    elapsed = time.perf_counter() - t0
    assert res.n_paths == n
    assert elapsed < 2.0
    assert np.all(np.isfinite(res.npv_inr))

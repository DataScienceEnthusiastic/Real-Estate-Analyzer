from __future__ import annotations

from typing import Any, Optional

from src.assumptions import AssumptionRegistry, load_scenario_set
from src.audit.trace import TraceCollector
from src.engine._shared import get_registry
from src.engine.acquisition import compute_acquisition_costs
from src.engine.benchmarks import compute_liquid_benchmarks
from src.engine.cashflow_ledger import (
    CashFlowLedger,
    build_underwriting_cashflow_ledger,
)
from src.engine.debt import calculate_monthly_emi, compute_loan_breakdown
from src.engine.exit import compute_exit_valuation
from src.engine.operations import compute_operating_cash_flows
from src.engine.returns import calculate_equity_irr, calculate_npv, calculate_xirr
from src.engine.tax import (
    collect_tax_warnings,
    compute_tax_multiplier,
    get_tax_rule_metadata,
)
from src.models import (
    FinancingInput,
    InvestorProfile,
    PropertyInput,
    ScenarioMatrixResult,
    StressTestResult,
    UnderwritingResult,
)


def run_scenario_underwriting(
    property_input: PropertyInput,
    financing_input: FinancingInput,
    investor: InvestorProfile,
    macro: Optional[dict[str, float]] = None,
    scenario_appreciation_rate: float = 0.08,
    scenario_vacancy_months: float = 1.0,
    scenario_loan_rate: float = 0.085,
    scenario_exit_discount_pct: float = 0.0,
    scenario_uc_delay_months: int = 0,
    assumptions: Optional[AssumptionRegistry] = None,
    trace: Optional[TraceCollector] = None,
) -> UnderwritingResult:
    """Executes a complete underwriting evaluation for a given scenario."""
    reg = get_registry(assumptions)
    acq = compute_acquisition_costs(property_input, financing_input, macro=macro, assumptions=reg, trace=trace)
    loan = compute_loan_breakdown(
        acq, financing_input, property_input, macro=macro,
        scenario_loan_rate=scenario_loan_rate,
        scenario_uc_delay_months=scenario_uc_delay_months,
        assumptions=reg,
        trace=trace,
    )
    annual_cfs = compute_operating_cash_flows(
        property_input, financing_input, investor, acq, loan, macro=macro,
        scenario_vacancy_months=scenario_vacancy_months,
        scenario_appreciation_rate=scenario_appreciation_rate,
        scenario_uc_delay_months=scenario_uc_delay_months,
        scenario_exit_discount_pct=scenario_exit_discount_pct,
        assumptions=reg,
        trace=trace,
    )
    exit_val = compute_exit_valuation(
        property_input, financing_input, investor, acq, loan, macro=macro,
        scenario_appreciation_rate=scenario_appreciation_rate,
        scenario_exit_discount_pct=scenario_exit_discount_pct,
        assumptions=reg,
        trace=trace,
    )

    cf_vector = [-loan.required_upfront_cash] + [cf.net_cash_flow for cf in annual_cfs]
    cf_vector[-1] += exit_val.net_exit_proceeds

    equity_irr = calculate_equity_irr(cf_vector)
    ledger: CashFlowLedger = build_underwriting_cashflow_ledger(
        loan=loan,
        annual_cash_flows=annual_cfs,
        exit_valuation=exit_val,
        holding_period_years=financing_input.holding_period_years,
    )
    equity_xirr = calculate_xirr(ledger.events)
    tax_warnings = collect_tax_warnings(
        investor=investor,
        holding_period_years=financing_input.holding_period_years,
        use_case=property_input.use_case,
        assumptions=reg,
        asset_class=getattr(property_input, "asset_class", "residential_flat"),
    )
    tax_meta = get_tax_rule_metadata(assumptions=reg)

    real_equity_irr = None
    if equity_irr is not None and (1.0 + financing_input.cpi_inflation_pct) > 0:
        real_equity_irr = (
            ((1.0 + equity_irr / 100.0) / (1.0 + financing_input.cpi_inflation_pct)) - 1.0
        ) * 100.0

    tax_mult = compute_tax_multiplier(investor, assumptions=reg)
    fd_post_tax = float(reg.get_value("liquid_benchmark_fd_rate_pct")) * max(0.0, 1.0 - investor.marginal_tax_slab_pct * tax_mult)
    npv_val = calculate_npv(cf_vector, fd_post_tax)

    if trace is not None:
        trace.add(
            output_name="equity_irr_pct",
            formula="brentq root r where sum(cf_t / (1 + r)^t) = 0 over annual cash flow vector",
            inputs={"holding_period_years": financing_input.holding_period_years, "cf_year0": cf_vector[0], "cf_terminal": cf_vector[-1]},
            result=equity_irr,
        )
        trace.add(
            output_name="equity_xirr_pct",
            formula="brentq root r where sum(cf_i / (1 + r)^((d_i - d_0)/365)) = 0 over dated cash flow ledger",
            inputs={"event_count": len(ledger.events), "ledger_total_inr": ledger.total()},
            result=equity_xirr,
            warnings=["XIRR uses dated cash flows and may differ from annual IRR."],
        )
        trace.add(
            output_name="npv_inr",
            formula="sum(cf_t / (1 + fd_post_tax)^t)",
            inputs={"discount_rate": fd_post_tax},
            result=npv_val,
            assumptions=["liquid_benchmark_fd_rate_pct", "health_education_cess_pct"],
        )

    fd_bench, nifty_bench = compute_liquid_benchmarks(
        required_upfront_cash=loan.required_upfront_cash,
        annual_cash_flows=annual_cfs,
        re_terminal_net_equity=exit_val.net_exit_proceeds,
        re_irr_pct=equity_irr,
        investor=investor,
        financing_input=financing_input,
        macro=macro,
        assumptions=reg,
        trace=trace,
    )

    y1_gross = annual_cfs[0].gross_annual_rent
    y1_noi = annual_cfs[0].noi
    gross_yield = (y1_gross / acq.all_in_acquisition_cost * 100.0) if acq.all_in_acquisition_cost > 0 else 0.0
    net_yield = (y1_noi / acq.all_in_acquisition_cost * 100.0) if acq.all_in_acquisition_cost > 0 else 0.0

    y1_emi = annual_cfs[0].annual_emi
    year_1_dscr = (y1_noi / y1_emi) if y1_emi > 0 else None
    dscr_samples = [cf.noi / cf.annual_emi for cf in annual_cfs if cf.annual_emi > 0 and cf.gross_annual_rent > 0]
    avg_dscr = (sum(dscr_samples) / len(dscr_samples)) if dscr_samples else year_1_dscr

    net_realizable_equity_trajectory = [loan.required_upfront_cash] + [
        cf.net_realizable_equity for cf in annual_cfs
    ]

    return UnderwritingResult(
        acquisition=acq,
        loan=loan,
        annual_cash_flows=annual_cfs,
        exit=exit_val,
        equity_cash_flow_vector=cf_vector,
        equity_irr_pct=equity_irr,
        npv_inr=npv_val,
        fd_benchmark=fd_bench,
        nifty_benchmark=nifty_bench,
        year_1_gross_yield_pct=gross_yield,
        year_1_net_yield_pct=net_yield,
        net_realizable_equity_trajectory=net_realizable_equity_trajectory,
        real_equity_irr_pct=real_equity_irr,
        year_1_dscr=year_1_dscr,
        avg_dscr=avg_dscr,
        scenario_appreciation_rate=scenario_appreciation_rate,
        scenario_loan_rate=scenario_loan_rate,
        scenario_vacancy_months=scenario_vacancy_months,
        scenario_exit_discount_pct=scenario_exit_discount_pct,
        scenario_uc_delay_months=scenario_uc_delay_months,
        equity_xirr_pct=equity_xirr,
        cash_flow_ledger=ledger,
        tax_warnings=tax_warnings,
        tax_rule_metadata=tax_meta,
    )


def run_full_underwriting_matrix(
    property_input: PropertyInput,
    financing_input: FinancingInput,
    investor: InvestorProfile,
    macro: Optional[dict[str, float]] = None,
    assumptions: Optional[AssumptionRegistry] = None,
    trace: Optional[TraceCollector] = None,
    scenario_set_name: str = "pune_default_scenario_set",
) -> ScenarioMatrixResult:
    """Runs Best, Base, and Worst scenarios from configured scenario set plus stress modules."""
    reg = get_registry(assumptions)
    scenario_cfg = load_scenario_set(scenario_set_name)
    upside = scenario_cfg["upside"]
    base_cfg = scenario_cfg["base"]
    downside = scenario_cfg["downside"]

    med_appreciation = property_input.appreciation_rate
    base_loan_rate = financing_input.home_loan_interest_rate_pct

    def _resolve_vacancy(mode: str) -> float:
        if mode == "best":
            return property_input.vacancy_months_best
        if mode == "worst":
            return property_input.vacancy_months_worst
        return property_input.vacancy_months_avg

    best_rate = base_loan_rate + float(upside["loan_rate_shock_pct"])
    if "min_loan_rate_pct" in upside:
        best_rate = max(float(upside["min_loan_rate_pct"]), best_rate)

    best_res = run_scenario_underwriting(
        property_input=property_input,
        financing_input=financing_input,
        investor=investor,
        macro=macro,
        scenario_appreciation_rate=med_appreciation + float(upside["appreciation_shift_pct"]),
        scenario_vacancy_months=_resolve_vacancy(str(upside["vacancy_mode"])),
        scenario_loan_rate=best_rate,
        scenario_exit_discount_pct=float(upside.get("exit_discount_pct", 0.0)),
        scenario_uc_delay_months=int(round(property_input.avg_uc_delay_months * float(upside.get("uc_delay_multiplier", 0.0)))),
        assumptions=reg,
    )

    base_res = run_scenario_underwriting(
        property_input=property_input,
        financing_input=financing_input,
        investor=investor,
        macro=macro,
        scenario_appreciation_rate=med_appreciation + float(base_cfg["appreciation_shift_pct"]),
        scenario_vacancy_months=_resolve_vacancy(str(base_cfg["vacancy_mode"])),
        scenario_loan_rate=base_loan_rate + float(base_cfg["loan_rate_shock_pct"]),
        scenario_exit_discount_pct=float(base_cfg.get("exit_discount_pct", 0.0)),
        scenario_uc_delay_months=int(round(property_input.avg_uc_delay_months * float(base_cfg.get("uc_delay_multiplier", 1.0)))),
        assumptions=reg,
        trace=trace,
    )

    worst_appr = med_appreciation + float(downside["appreciation_shift_pct"])
    if "min_appreciation_pct" in downside:
        worst_appr = max(float(downside["min_appreciation_pct"]), worst_appr)
    worst_exit_disc = (
        property_input.exit_discount_stress_pct
        if downside.get("exit_discount_mode") == "property_stress"
        else float(downside.get("exit_discount_pct", 0.0))
    )

    worst_res = run_scenario_underwriting(
        property_input=property_input,
        financing_input=financing_input,
        investor=investor,
        macro=macro,
        scenario_appreciation_rate=worst_appr,
        scenario_vacancy_months=_resolve_vacancy(str(downside["vacancy_mode"])),
        scenario_loan_rate=base_loan_rate + float(downside["loan_rate_shock_pct"]),
        scenario_exit_discount_pct=worst_exit_disc,
        scenario_uc_delay_months=int(round(property_input.avg_uc_delay_months * float(downside.get("uc_delay_multiplier", 1.5)))),
        assumptions=reg,
    )

    base_emi = base_res.loan.monthly_emi
    emi_100bps = calculate_monthly_emi(base_res.loan.loan_amount, base_loan_rate + 0.01, financing_input.loan_tenure_years)
    emi_200bps = calculate_monthly_emi(base_res.loan.loan_amount, base_loan_rate + 0.02, financing_input.loan_tenure_years)
    stressed_foir_200 = (investor.existing_monthly_emis_inr + emi_200bps) / investor.net_monthly_income_inr if investor.net_monthly_income_inr > 0 else 1.0

    rate_status = "FAIL" if stressed_foir_200 > 0.60 else ("WARN" if stressed_foir_200 > 0.50 else "PASS")
    stress_rate = StressTestResult(
        name="Interest Rate Shock (+100 bps & +200 bps)",
        description="Assesses EMI escalation and stressed debt servicing ratio under sharp rate tightening.",
        metrics={
            "base_monthly_emi": base_emi,
            "emi_plus_100bps": emi_100bps,
            "emi_plus_200bps": emi_200bps,
            "delta_emi_100bps": emi_100bps - base_emi,
            "delta_emi_200bps": emi_200bps - base_emi,
            "stressed_foir_200bps": stressed_foir_200 * 100.0,
        },
        status=rate_status,
        notes=[
            f"+100 bps increases monthly EMI by INR {int(round(emi_100bps - base_emi)):,}.",
            f"+200 bps increases monthly EMI by INR {int(round(emi_200bps - base_emi)):,}, pushing FOIR to {stressed_foir_200*100:.1f}%.",
        ],
    )

    base_rent = property_input.monthly_rent_inr
    additional_vacancy_drain = base_rent * max(0.0, 6.0 - property_input.vacancy_months_avg)
    post_purchase_cash = max(0.0, investor.total_liquid_savings_inr - base_res.loan.required_upfront_cash)
    monthly_obligations = investor.monthly_living_expenses_inr + investor.existing_monthly_emis_inr + base_emi
    remaining_buffer_after_shock = (post_purchase_cash - additional_vacancy_drain) / monthly_obligations if monthly_obligations > 0 else 0.0

    vac_status = "FAIL" if remaining_buffer_after_shock < 1.0 else ("WARN" if remaining_buffer_after_shock < 3.0 else "PASS")
    stress_vac = StressTestResult(
        name=f"Extended Vacancy Shock (6 Mo Total / +{6.0 - property_input.vacancy_months_avg:.2f} Incremental Mo vs. Base)",
        description="Simulates extended tenant search period and its impact on emergency liquidity reserves.",
        metrics={
            "vacancy_cash_drain": additional_vacancy_drain,
            "post_purchase_cash": post_purchase_cash,
            "remaining_buffer_months": remaining_buffer_after_shock,
        },
        status=vac_status,
        notes=[
            f"6 months vacancy creates an additional cash drain of INR {int(round(additional_vacancy_drain)):,}.",
            f"Remaining liquid buffer post-shock covers {remaining_buffer_after_shock:.1f} months of obligations.",
        ],
    )

    early_exit_financing = FinancingInput(
        desired_ltv_pct=financing_input.desired_ltv_pct,
        home_loan_interest_rate_pct=financing_input.home_loan_interest_rate_pct,
        loan_tenure_years=financing_input.loan_tenure_years,
        holding_period_years=3,
        annual_rent_escalation_pct=financing_input.annual_rent_escalation_pct,
        monthly_society_maintenance_inr=financing_input.monthly_society_maintenance_inr,
        annual_property_tax_inr=financing_input.annual_property_tax_inr,
        interiors_and_misc_inr=financing_input.interiors_and_misc_inr,
        nifty_benchmark_cagr_pct=financing_input.nifty_benchmark_cagr_pct,
        cpi_inflation_pct=financing_input.cpi_inflation_pct,
        capex_and_turnover_reserve_pct=financing_input.capex_and_turnover_reserve_pct,
        loan_origination_and_motd_pct=financing_input.loan_origination_and_motd_pct,
        mean_revert_appreciation_after_yr5=financing_input.mean_revert_appreciation_after_yr5,
        long_term_appreciation_anchor_pct=financing_input.long_term_appreciation_anchor_pct,
        annual_prepayment_inr=getattr(financing_input, "annual_prepayment_inr", 0.0),
    )
    early_exit_res = run_scenario_underwriting(
        property_input=property_input,
        financing_input=early_exit_financing,
        investor=investor,
        macro=macro,
        scenario_appreciation_rate=med_appreciation,
        scenario_vacancy_months=property_input.vacancy_months_worst,
        scenario_loan_rate=base_loan_rate,
        scenario_exit_discount_pct=property_input.exit_discount_stress_pct,
        scenario_uc_delay_months=0,
        assumptions=reg,
    )
    total_cash_invested_3yr = base_res.loan.required_upfront_cash + sum(
        max(0.0, -cf.net_cash_flow) for cf in early_exit_res.annual_cash_flows
    )
    net_recovered_3yr = early_exit_res.exit.net_exit_proceeds
    capital_recovery_pct = (net_recovered_3yr / total_cash_invested_3yr * 100.0) if total_cash_invested_3yr > 0 else 0.0

    exit_status = "FAIL" if capital_recovery_pct < 70.0 else ("WARN" if capital_recovery_pct < 95.0 else "PASS")
    stress_exit = StressTestResult(
        name="Forced Distress Exit at Year 3",
        description=f"Forced Distress Exit at Year 3 (Applies {property_input.exit_discount_stress_pct*100:.0f}% Haircut + Worst-Case Vacancy {property_input.vacancy_months_worst:.1f} Mo/yr in Yrs 1–3)",
        metrics={
            "total_cash_invested_3yr": total_cash_invested_3yr,
            "net_recovered_3yr": net_recovered_3yr,
            "capital_recovery_pct": capital_recovery_pct,
            "exit_discount_applied_pct": property_input.exit_discount_stress_pct * 100.0,
        },
        status=exit_status,
        notes=[
            f"Net recovered cash: INR {int(round(net_recovered_3yr)):,} against INR {int(round(total_cash_invested_3yr)):,} total equity invested.",
            f"Capital recovery ratio: {capital_recovery_pct:.1f}%.",
        ],
    )

    return ScenarioMatrixResult(
        best=best_res,
        base=base_res,
        worst=worst_res,
        stress_interest_rate_shock=stress_rate,
        stress_vacancy_shock=stress_vac,
        stress_forced_exit_year_3=stress_exit,
    )


def buy_vs_rent(
    property_input: PropertyInput,
    financing_input: FinancingInput,
    investor: InvestorProfile,
    macro: Optional[dict[str, float]] = None,
    base_res: Optional[UnderwritingResult] = None,
    invest_return_pct: Optional[float] = None,
    renter_move_friction_months: float = 0.0,
    assumptions: Optional[AssumptionRegistry] = None,
) -> dict[str, Any]:
    """
    Compares buying the property vs. keeping renting and investing the saved down payment
    plus yearly cash-flow difference into a diversified portfolio (default: Nifty 50 CAGR).
    """
    reg = get_registry(assumptions)
    if base_res is None:
        base_res = run_scenario_underwriting(
            property_input=property_input,
            financing_input=financing_input,
            investor=investor,
            macro=macro,
            scenario_appreciation_rate=property_input.appreciation_rate,
            scenario_vacancy_months=property_input.vacancy_months_avg,
            scenario_loan_rate=financing_input.home_loan_interest_rate_pct,
            scenario_exit_discount_pct=0.0,
            scenario_uc_delay_months=int(round(property_input.avg_uc_delay_months)),
            assumptions=reg,
        )

    h = financing_input.holding_period_years
    tax_mult = compute_tax_multiplier(investor, assumptions=reg)
    eq_exemption = float(reg.get_value("equity_ltcg_annual_exemption_inr"))
    eq_ltcg_rate = float(reg.get_value("equity_ltcg_rate_pct"))
    eq_stcg_rate = float(reg.get_value("equity_stcg_rate_pct"))
    r_gross = (
        float(invest_return_pct)
        if invest_return_pct is not None
        else float(financing_input.nifty_benchmark_cagr_pct)
    )

    upfront = base_res.loan.required_upfront_cash
    buy_trajectory: list[float] = [upfront]
    for idx, cf in enumerate(base_res.annual_cash_flows, start=1):
        if idx == h:
            buy_trajectory.append(base_res.exit.net_exit_proceeds)
        else:
            buy_trajectory.append(cf.net_realizable_equity)

    rent_corpus = upfront
    rent_principal = upfront
    rent_invest_trajectory: list[float] = [rent_corpus]
    rent_schedule_annual: list[float] = []

    for idx, cf in enumerate(base_res.annual_cash_flows, start=1):
        esc_mult = (1.0 + financing_input.annual_rent_escalation_pct) ** (idx - 1)
        annual_rent_t = property_input.monthly_rent_inr * 12.0 * esc_mult
        rent_schedule_annual.append(annual_rent_t)

        relocation_cost = (
            property_input.monthly_rent_inr * esc_mult * renter_move_friction_months
            if (renter_move_friction_months > 0.0 and property_input.use_case == "self_use" and idx % 3 == 0)
            else 0.0
        )

        annual_savings = (-cf.net_cash_flow) - relocation_cost
        pre_wd = rent_corpus * (1.0 + r_gross)
        if annual_savings >= 0.0:
            rent_corpus = max(0.0, pre_wd + annual_savings)
            rent_principal += annual_savings
        else:
            withdrawal = min(pre_wd, -annual_savings)
            if pre_wd > 0.0:
                cost_fraction = min(1.0, rent_principal / pre_wd)
                principal_wd = withdrawal * cost_fraction
                realized_gain = max(0.0, withdrawal - principal_wd)
                rent_principal = max(0.0, rent_principal - principal_wd)
                wd_tax = (
                    max(0.0, realized_gain - eq_exemption) * eq_ltcg_rate * tax_mult
                    if idx > 1
                    else realized_gain * eq_stcg_rate * tax_mult
                )
                rent_corpus = max(0.0, pre_wd - withdrawal - wd_tax)
            else:
                rent_corpus = 0.0
        rent_invest_trajectory.append(rent_corpus)

    rent_cap_gain = max(0.0, rent_corpus - rent_principal)
    rent_exit_tax = max(0.0, rent_cap_gain - eq_exemption) * eq_ltcg_rate * tax_mult
    rent_ending_net_worth = max(0.0, rent_corpus - rent_exit_tax)
    rent_invest_trajectory[-1] = rent_ending_net_worth

    buy_ending_net_worth = buy_trajectory[-1]
    buy_minus_rent = buy_ending_net_worth - rent_ending_net_worth
    crossover_yr = next(
        (yr for yr in range(1, len(buy_trajectory)) if buy_trajectory[yr] > rent_invest_trajectory[yr]),
        None,
    )

    return {
        "years": list(range(0, h + 1)),
        "buy_trajectory": buy_trajectory,
        "rent_invest_trajectory": rent_invest_trajectory,
        "rent_schedule_annual": rent_schedule_annual,
        "cumulative_rent_paid": float(sum(rent_schedule_annual)),
        "buy_ending_net_worth": float(buy_ending_net_worth),
        "rent_ending_net_worth": float(rent_ending_net_worth),
        "buy_minus_rent_inr": float(buy_minus_rent),
        "winner": "BUY" if buy_ending_net_worth >= rent_ending_net_worth else "RENT",
        "crossover_year": crossover_yr,
        "invest_return_pretax_pct": r_gross * 100.0,
    }

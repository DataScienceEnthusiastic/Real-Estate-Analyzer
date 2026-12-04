from __future__ import annotations

from typing import Any, Optional
from src.assumptions import load_underwriting_profile
from src.audit.trace import TraceCollector
from src.charts import format_inr
from src.models import (
    GateResult,
    InvestorProfile,
    MasterVerdict,
    PropertyInput,
    ScenarioMatrixResult,
)


def _resolve_profile(underwriting_profile: Optional[dict[str, Any]]) -> dict[str, Any]:
    return underwriting_profile if underwriting_profile is not None else load_underwriting_profile("moderate")


def evaluate_gate_1_affordability(
    investor: InvestorProfile,
    base_emi: float,
    required_upfront_cash: float,
    underwriting_profile: Optional[dict[str, Any]] = None,
) -> GateResult:
    """
    Gate 1 — Affordability & Liquidity Safety
    Ensures the investor has sufficient upfront capital and debt servicing capacity.
    """
    profile = _resolve_profile(underwriting_profile)
    min_buffer_fail = float(profile["min_down_payment_buffer_months_fail"])
    max_foir_pass = float(profile["max_foir_pass"])
    max_foir_warn = float(profile["max_foir_warn"])
    max_conc_pct = float(profile["max_upfront_concentration_pct"])

    post_purchase_cash = investor.total_liquid_savings_inr - required_upfront_cash
    monthly_obligations = investor.monthly_living_expenses_inr + investor.existing_monthly_emis_inr + base_emi
    min_required_reserve = (investor.emergency_buffer_months_target * monthly_obligations) + investor.upcoming_cash_need_inr

    foir = (investor.existing_monthly_emis_inr + base_emi) / investor.net_monthly_income_inr if investor.net_monthly_income_inr > 0 else 1.0
    upfront_to_savings_pct = (required_upfront_cash / investor.total_liquid_savings_inr * 100.0) if investor.total_liquid_savings_inr > 0 else 100.0

    metrics = {
        "required_upfront_cash": required_upfront_cash,
        "post_purchase_liquid_cash": post_purchase_cash,
        "monthly_obligations": monthly_obligations,
        "min_required_reserve": min_required_reserve,
        "foir_pct": foir * 100.0,
        "buffer_months_actual": (post_purchase_cash / monthly_obligations) if monthly_obligations > 0 else 0.0,
        "upfront_to_savings_pct": upfront_to_savings_pct,
    }

    reasons: list[str] = []
    status = "PASS"

    if post_purchase_cash < 0:
        status = "FAIL"
        reasons.append(f"Not enough cash upfront: Down payment + buying fees ({format_inr(required_upfront_cash, precision=1)}) exceed your available savings ({format_inr(investor.total_liquid_savings_inr, precision=1)}).")
    elif post_purchase_cash < (min_buffer_fail * monthly_obligations):
        status = "FAIL"
        reasons.append(f"Safety net too thin: Leftover cash after buying covers only {metrics['buffer_months_actual']:.1f} months of living costs & EMIs (minimum safe floor is {min_buffer_fail:.0f} months).")
    elif foir > max_foir_warn:
        status = "FAIL"
        reasons.append(f"Loan EMI too heavy: Total monthly EMIs take up {foir * 100:.1f}% of your take-home pay, above the {max_foir_warn * 100:.1f}% safe limit.")

    if status != "FAIL":
        if post_purchase_cash < min_required_reserve:
            status = "WARN"
            shortfall = min_required_reserve - post_purchase_cash
            reasons.append(f"Low emergency buffer: Leftover cash ({format_inr(post_purchase_cash, precision=1)}) is below your {investor.emergency_buffer_months_target:.0f}-month emergency fund + planned cash need ({format_inr(min_required_reserve, precision=1)}; short by {format_inr(shortfall, precision=1)}).")
        if max_foir_pass < foir <= max_foir_warn:
            status = "WARN"
            reasons.append(f"High EMI load: Monthly EMIs ({format_inr(investor.existing_monthly_emis_inr + base_emi, precision=0)}/mo) take up {foir * 100:.1f}% of your {format_inr(investor.net_monthly_income_inr, precision=1)} income (above the comfortable {max_foir_pass * 100:.0f}% mark).")

    if not reasons:
        reasons.append(
            f"Pass: Monthly EMIs ({format_inr(investor.existing_monthly_emis_inr + base_emi, precision=0)}/mo) are {foir * 100:.1f}% of your {format_inr(investor.net_monthly_income_inr, precision=1)} income, "
            f"and leftover cash ({format_inr(post_purchase_cash, precision=1)}) covers {metrics['buffer_months_actual']:.1f} months of {format_inr(monthly_obligations, precision=0)}/mo expenses."
        )

    if status != "FAIL" and upfront_to_savings_pct > max_conc_pct:
        reasons.append(f"Concentration Note: This puts {format_inr(required_upfront_cash, precision=1)} out of {format_inr(investor.total_liquid_savings_inr, precision=1)} savings ({upfront_to_savings_pct:.1f}%) into one property that takes time to sell.")

    return GateResult(
        gate_number=1,
        name="Affordability & Safety Net",
        status=status,
        metrics=metrics,
        reasons=reasons,
    )


def evaluate_gate_2_downside_survival(
    investor: InvestorProfile,
    property_input: PropertyInput,
    holding_period_years: int,
    matrix: ScenarioMatrixResult,
    underwriting_profile: Optional[dict[str, Any]] = None,
) -> GateResult:
    """
    Gate 2 — Downside Survival & Liquidity Risk
    Tests resilience against a +200 bps mortgage rate shock, extended vacancy, micro-market overhang,
    and Year-3 forced distress liquidation.
    """
    profile = _resolve_profile(underwriting_profile)
    max_stressed_warn = float(profile["max_stressed_foir_warn"])
    max_stressed_fail = float(profile["max_stressed_foir_fail"])
    min_vac_fail = float(profile["min_vacancy_buffer_months_fail"])
    min_vac_warn = float(profile["min_vacancy_buffer_months_warn"])
    max_qts = float(profile["max_quarters_to_sell_warn"])
    min_yr3_pass = float(profile["min_year3_recovery_pass"])
    min_yr3_fail = float(profile["min_year3_recovery_fail"])

    stressed_rate_metrics = matrix.stress_interest_rate_shock.metrics
    stressed_foir_200 = stressed_rate_metrics.get("stressed_foir_200bps", 0.0) / 100.0
    stressed_emi_200 = stressed_rate_metrics.get("emi_plus_200bps", 0.0) + investor.existing_monthly_emis_inr

    vac_metrics = matrix.stress_vacancy_shock.metrics
    remaining_vac_buffer_months = vac_metrics.get("remaining_buffer_months", 0.0)
    vac_drain_inr = vac_metrics.get("vacancy_cash_drain", 0.0)
    vac_remaining_cash_inr = max(0.0, vac_metrics.get("post_purchase_cash", 0.0) - vac_drain_inr)

    # Forced exit at Year 3 recovery ratio
    yr3_exit_metrics = matrix.stress_forced_exit_year_3.metrics
    raw_yr3_recovery = yr3_exit_metrics.get("capital_recovery_pct", 0.0)
    yr3_capital_recovery_ratio = raw_yr3_recovery / 100.0 if raw_yr3_recovery > 1.0 else raw_yr3_recovery
    yr3_cash_invested = yr3_exit_metrics.get("total_cash_invested_3yr", 0.0)
    yr3_net_recovered = yr3_exit_metrics.get("net_recovered_3yr", 0.0)

    is_low_liquidity = (property_input.liquidity_tier.lower() == "low") or (property_input.quarters_to_sell > max_qts)
    has_short_horizon = holding_period_years < 5
    has_cash_need = investor.upcoming_cash_need_inr > 0

    metrics = {
        "stressed_foir_200bps": stressed_foir_200 * 100.0,
        "stressed_emi_200bps": stressed_emi_200,
        "remaining_buffer_months_after_vacancy": remaining_vac_buffer_months,
        "remaining_vac_cash_inr": vac_remaining_cash_inr,
        "vac_drain_inr": vac_drain_inr,
        "liquidity_tier": property_input.liquidity_tier,
        "quarters_to_sell": property_input.quarters_to_sell,
        "holding_period_years": holding_period_years,
        "yr3_capital_recovery_pct": yr3_capital_recovery_ratio * 100.0,
        "yr3_cash_invested_inr": yr3_cash_invested,
        "yr3_net_recovered_inr": yr3_net_recovered,
    }

    reasons: list[str] = []
    status = "PASS"

    if stressed_foir_200 > max_stressed_fail:
        status = "FAIL"
        reasons.append(f"Interest rate shock risk: A +2% loan rate hike pushes EMIs to {format_inr(stressed_emi_200, precision=0)}/mo ({stressed_foir_200 * 100:.1f}% of your {format_inr(investor.net_monthly_income_inr, precision=1)} income, above {max_stressed_fail * 100:.1f}% limit).")
    elif remaining_vac_buffer_months < min_vac_fail:
        status = "FAIL"
        reasons.append(f"Vacancy cash crunch: A 6-month empty period costs {format_inr(vac_drain_inr, precision=1)} extra and drops leftover cash to {format_inr(vac_remaining_cash_inr, precision=1)} ({remaining_vac_buffer_months:.1f} months left).")
    elif yr3_capital_recovery_ratio < min_yr3_fail and (has_short_horizon or has_cash_need):
        status = "FAIL"
        reasons.append(f"Heavy loss on early sale: A forced Year-3 sale gives back {format_inr(yr3_net_recovered, precision=1)} out of {format_inr(yr3_cash_invested, precision=1)} put in ({yr3_capital_recovery_ratio * 100:.1f}%, < {min_yr3_fail * 100:.0f}% floor), risky with a {holding_period_years}y plan or upcoming cash need.")

    if status != "FAIL":
        if max_stressed_warn < stressed_foir_200 <= max_stressed_fail:
            status = "WARN"
            reasons.append(f"Tight EMI cushion: A +2% rate hike pushes EMIs to {format_inr(stressed_emi_200, precision=0)}/mo ({stressed_foir_200 * 100:.1f}% of income).")
        if remaining_vac_buffer_months < min_vac_warn:
            status = "WARN"
            reasons.append(f"Thin vacancy buffer: A 6-month empty period costs {format_inr(vac_drain_inr, precision=1)} and leaves {format_inr(vac_remaining_cash_inr, precision=1)} ({remaining_vac_buffer_months:.1f} months).")
        if is_low_liquidity:
            status = "WARN"
            reasons.append(f"Slow resale market: Area resale speed is '{property_input.liquidity_tier}' (about {property_input.quarters_to_sell:.1f} quarters to sell, vs. {max_qts:.1f}-quarter comfort limit).")
        if yr3_capital_recovery_ratio < min_yr3_pass:
            status = "WARN"
            reasons.append(f"Early-sale loss risk: A forced Year-3 sale returns {format_inr(yr3_net_recovered, precision=1)} out of {format_inr(yr3_cash_invested, precision=1)} put in ({yr3_capital_recovery_ratio * 100:.1f}%, below {min_yr3_pass * 100:.1f}% safe mark).")

    if not reasons:
        reasons.append(
            f"Pass: With a +2% rate hike, EMIs are {format_inr(stressed_emi_200, precision=0)}/mo ({stressed_foir_200 * 100:.1f}% of pay); "
            f"6-mo vacancy leaves {format_inr(vac_remaining_cash_inr, precision=1)} ({remaining_vac_buffer_months:.1f} mo buffer); "
            f"forced Year-3 sale returns {format_inr(yr3_net_recovered, precision=1)} of {format_inr(yr3_cash_invested, precision=1)} put in ({yr3_capital_recovery_ratio * 100:.1f}%)."
        )

    # Contextual Governance Advisories (Informational)
    if property_input.jurisdiction.lower() == "cantonment":
        reasons.append("Cantonment Area Title Check: Verify freehold vs. Old Grant / leasehold ownership and Pune Cantonment Board building/redevelopment rules.")
    if property_input.quarters_to_sell < 1.0:
        reasons.append("Resale Time Note: Low unsold builder stock (< 1 quarter) shows a mature area; reselling an individual flat usually still takes 3–6 months.")

    return GateResult(
        gate_number=2,
        name="Tough Times & Resale Risk",
        status=status,
        metrics=metrics,
        reasons=reasons,
    )


def evaluate_gate_3_yield_valuation(
    property_input: PropertyInput,
    investor: InvestorProfile,
    matrix: ScenarioMatrixResult,
    underwriting_profile: Optional[dict[str, Any]] = None,
) -> GateResult:
    """
    Gate 3 — Cash Flow, Yield & Valuation Sanity
    Validates gross/net yields, micro-market Ready Reckoner premiums, and monthly operating deficits.
    """
    profile = _resolve_profile(underwriting_profile)
    max_market_rr = float(profile["max_market_to_rr_warn"])
    min_net_yield = float(profile["min_net_yield_investment_warn"])
    min_dscr_note = float(profile["min_dscr_note_threshold"])

    base_res = matrix.base
    y1_cf = base_res.annual_cash_flows[0]
    all_in_cost = base_res.acquisition.all_in_acquisition_cost
    rr_market_val = base_res.acquisition.rr_market_value

    net_rental_yield = base_res.year_1_net_yield_pct
    gross_rental_yield = base_res.year_1_gross_yield_pct

    # Market to Ready Reckoner valuation ratio
    market_to_rr_ratio = (property_input.agreement_value_inr / rr_market_val) if rr_market_val > 0 else 1.0

    monthly_cash_deficit = max(0.0, -y1_cf.net_cash_flow / 12.0)
    monthly_disposable_surplus = max(
        0.0,
        investor.net_monthly_income_inr - (investor.monthly_living_expenses_inr + investor.existing_monthly_emis_inr + base_res.loan.monthly_emi)
    )

    metrics = {
        "gross_rental_yield_pct": gross_rental_yield,
        "net_rental_yield_pct": net_rental_yield,
        "market_to_rr_ratio": market_to_rr_ratio,
        "year_1_monthly_deficit": monthly_cash_deficit,
        "monthly_disposable_surplus": monthly_disposable_surplus,
        "year_1_dscr": base_res.year_1_dscr,
    }

    reasons: list[str] = []
    status = "PASS"

    # Severe cash-flow deficit exceeding disposable capacity
    if monthly_cash_deficit > (monthly_disposable_surplus + 0.10 * investor.net_monthly_income_inr):
        status = "FAIL"
        reasons.append(f"Monthly shortfall too high: Year-1 extra monthly cost ({format_inr(monthly_cash_deficit, precision=1)}) is higher than your spare monthly income ({format_inr(monthly_disposable_surplus, precision=1)}).")

    if status != "FAIL":
        if market_to_rr_ratio > max_market_rr:
            status = "WARN"
            reasons.append(f"Price looks high vs. govt rate: Asking price ({format_inr(property_input.agreement_value_inr, precision=1)}) is {market_to_rr_ratio:.2f}x the government Ready Reckoner rate ({format_inr(rr_market_val, precision=1)}; comfort limit {max_market_rr:.1f}x).")
        if property_input.use_case == "investment_rental" and net_rental_yield < min_net_yield:
            status = "WARN"
            reasons.append(f"Low rental return: Net rent kept after expenses is {format_inr(y1_cf.noi, precision=1)}/yr ({format_inr(y1_cf.noi / 12.0, precision=0)}/mo) = {net_rental_yield:.2f}% per year on {format_inr(all_in_cost, precision=1)} cost (< {min_net_yield:.1f}% hurdle).")
        if monthly_cash_deficit > monthly_disposable_surplus and monthly_cash_deficit > 0:
            status = "WARN"
            reasons.append(f"Monthly out-of-pocket drain: Extra monthly cost ({format_inr(monthly_cash_deficit, precision=1)}) exceeds your spare salary ({format_inr(monthly_disposable_surplus, precision=1)}) and requires dipping into savings.")

    if not reasons:
        reasons.append(f"Pass: Net rent kept is {format_inr(y1_cf.noi / 12.0, precision=0)}/mo ({net_rental_yield:.2f}% yield), asking price ({format_inr(property_input.agreement_value_inr, precision=1)}) vs. govt rate ({format_inr(rr_market_val, precision=1)}) is {market_to_rr_ratio:.2f}x.")

    if property_input.use_case == "investment_rental" and base_res.year_1_dscr is not None and base_res.year_1_dscr < min_dscr_note:
        net_rent_mo = y1_cf.noi / 12.0
        emi_shortfall_mo = max(0.0, base_res.loan.monthly_emi - net_rent_mo)
        reasons.append(
            f"Rent vs. EMI Note: Year-1 net rent ({format_inr(net_rent_mo, precision=0)}/mo) covers {base_res.year_1_dscr*100:.0f}% of your "
            f"{format_inr(base_res.loan.monthly_emi, precision=0)} EMI; the remaining {format_inr(emi_shortfall_mo, precision=0)}/mo "
            f"({100 - base_res.year_1_dscr*100:.0f}%) comes from your salary."
        )

    return GateResult(
        gate_number=3,
        name="Rent, Monthly Cost & Fair Price",
        status=status,
        metrics=metrics,
        reasons=reasons,
    )


def evaluate_gate_4_wealth_creation(
    property_input: PropertyInput,
    matrix: ScenarioMatrixResult,
    underwriting_profile: Optional[dict[str, Any]] = None,
) -> GateResult:
    """
    Gate 4 — Wealth Creation & Opportunity Cost
    Compares real estate equity returns against SBI post-tax Fixed Deposits and Nifty 50 TRI under parity.
    """
    profile = _resolve_profile(underwriting_profile)
    risk_premium = float(profile["gate4_risk_premium_pct"])
    self_use_lag_fail = float(profile["self_use_fd_lag_fail_pct"])
    self_use_pass_prem = float(profile["self_use_fd_premium_pass_pct"])
    self_use_preserve_ratio = float(profile["self_use_wealth_preservation_ratio"])

    base_res = matrix.base
    equity_irr = base_res.equity_irr_pct
    fd_rate = base_res.fd_benchmark.annual_return_pct
    nifty_cagr = base_res.nifty_benchmark.annual_return_pct
    nifty_post_tax_irr = base_res.nifty_benchmark.post_tax_irr_pct

    re_terminal_equity = base_res.exit.net_exit_proceeds
    fd_terminal = base_res.fd_benchmark.terminal_wealth_post_tax
    nifty_terminal = base_res.nifty_benchmark.terminal_wealth_post_tax

    advantage_vs_nifty = base_res.nifty_benchmark.net_wealth_advantage_inr
    advantage_vs_fd = base_res.fd_benchmark.net_wealth_advantage_inr

    risk_adjusted_hurdle = fd_rate + risk_premium

    metrics = {
        "base_equity_irr_pct": equity_irr,
        "real_equity_irr_pct": base_res.real_equity_irr_pct,
        "fd_benchmark_return_pct": fd_rate,
        "nifty_benchmark_return_pct": nifty_cagr,
        "nifty_post_tax_irr_pct": nifty_post_tax_irr,
        "risk_adjusted_hurdle_pct": risk_adjusted_hurdle,
        "re_terminal_net_equity": re_terminal_equity,
        "fd_terminal_wealth": fd_terminal,
        "nifty_terminal_wealth": nifty_terminal,
        "advantage_vs_fd": advantage_vs_fd,
        "advantage_vs_nifty": advantage_vs_nifty,
    }

    reasons: list[str] = []
    status = "PASS"

    if equity_irr is None:
        status = "FAIL"
        reasons.append("Loss-making return: Your money earns a negative annual return over this holding period.")
    elif property_input.use_case == "investment_rental":
        if equity_irr <= fd_rate:
            status = "FAIL"
            reasons.append(f"Worse than a Bank FD: Your annual return ({equity_irr:.2f}%) is lower than a safe post-tax SBI FD ({fd_rate:.2f}%).")
        elif equity_irr >= risk_adjusted_hurdle:
            status = "PASS"
            nifty_irr_str = f"{nifty_post_tax_irr:.2f}%" if nifty_post_tax_irr is not None else f"{nifty_cagr:.2f}%"
            reasons.append(f"Pass: Your annual return ({equity_irr:.2f}%) clears the post-tax FD + {risk_premium:.0f}% extra reward target ({risk_adjusted_hurdle:.2f}%). vs. Nifty 50 ({nifty_irr_str} after tax): Property gives {format_inr(re_terminal_equity, precision=1)} vs. Nifty {format_inr(nifty_terminal, precision=1)} (difference: {base_res.nifty_benchmark.irr_spread_pct:+.2f}%).")
        else:
            status = "WARN"
            reasons.append(f"Low extra reward: Your annual return ({equity_irr:.2f}%) beats post-tax SBI FD ({fd_rate:.2f}%), giving {format_inr(re_terminal_equity, precision=1)} vs. FD {format_inr(fd_terminal, precision=1)}, but misses the +{risk_premium:.0f}% extra reward target ({risk_adjusted_hurdle:.2f}%).")
    else:
        if equity_irr < fd_rate - self_use_lag_fail:
            status = "FAIL"
            reasons.append(f"High financial cost for self-use: Your annual return ({equity_irr:.2f}%) trails a safe post-tax SBI FD ({fd_rate:.2f}%) by more than {self_use_lag_fail:.0f}%.")
        elif equity_irr >= fd_rate + self_use_pass_prem or re_terminal_equity >= self_use_preserve_ratio * fd_terminal:
            status = "PASS"
            reasons.append(f"Pass: Self-use annual return ({equity_irr:.2f}%) preserves wealth well compared to a safe Bank FD ({fd_rate:.2f}%) while giving you a home.")
        else:
            status = "WARN"
            reasons.append(f"Modest return for self-use: Your annual return ({equity_irr:.2f}%) is somewhat lower than keeping cash in a liquid Bank FD ({fd_rate:.2f}%).")

    return GateResult(
        gate_number=4,
        name="Profit vs. Bank FD & Stock Market",
        status=status,
        metrics=metrics,
        reasons=reasons,
    )


def evaluate_master_verdict(
    investor: InvestorProfile,
    property_input: PropertyInput,
    financing_input: FinancingInput,
    matrix: ScenarioMatrixResult,
    underwriting_profile: Optional[dict[str, Any]] = None,
    trace: Optional[TraceCollector] = None,
) -> MasterVerdict:
    """
    Executes all 4 hierarchical gates and synthesizes the definitive Go / Caution / No-Go verdict.
    """
    profile = _resolve_profile(underwriting_profile)
    base_res = matrix.base

    gate_1 = evaluate_gate_1_affordability(
        investor=investor,
        base_emi=base_res.loan.monthly_emi,
        required_upfront_cash=base_res.loan.required_upfront_cash,
        underwriting_profile=profile,
    )
    gate_2 = evaluate_gate_2_downside_survival(
        investor=investor,
        property_input=property_input,
        holding_period_years=financing_input.holding_period_years,
        matrix=matrix,
        underwriting_profile=profile,
    )
    gate_3 = evaluate_gate_3_yield_valuation(
        property_input=property_input,
        investor=investor,
        matrix=matrix,
        underwriting_profile=profile,
    )
    gate_4 = evaluate_gate_4_wealth_creation(
        property_input=property_input,
        matrix=matrix,
        underwriting_profile=profile,
    )

    all_gates = [gate_1, gate_2, gate_3, gate_4]

    # Master verdict logic:
    # 1. NO-GO (Red): Gate 1 or Gate 2 is FAIL or (investment_rental and Gate 4 is FAIL)
    if (
        gate_1.status == "FAIL"
        or gate_2.status == "FAIL"
        or (property_input.use_case == "investment_rental" and gate_4.status == "FAIL")
    ):
        status = "NO-GO"
        color = "red"
        summary = "HIGH RISK — DO NOT BUY AS-IS: This deal fails essential safety checks (affordability, surviving tough times, or beating a basic Bank FD)."
    # 2. GO (Green): All 4 gates PASS
    elif all(g.status == "PASS" for g in all_gates):
        status = "GO"
        color = "green"
        summary = "STRONG BUY: This deal passes all 4 safety checks — affordable EMIs, safe cash buffer, fair price, and solid returns vs. Bank FD."
    # 3. CAUTION (Amber): All remaining cases
    else:
        status = "CAUTION"
        color = "amber"
        summary = "PROCEED WITH CARE: You can afford the EMIs, but watch out for a high asking price, low rental return, or lower profit than safer options."

    verdict = MasterVerdict(
        status=status,
        color=color,
        summary=summary,
        gates=all_gates,
    )
    if trace is not None:
        inputs_map = {f"gate_{g.gate_number}": g.status for g in all_gates}
        inputs_map["underwriting_profile"] = str(profile.get("profile_name", "moderate"))
        trace.add(
            output_name="decision_verdict",
            formula="hierarchical 4-gate pass/warn/fail evaluation against underwriting profile",
            inputs=inputs_map,
            result=status,
            warnings=["Underwriting profile thresholds are migrated baseline rules pending credit calibration."]
            if profile.get("confidence") == "low"
            else [],
        )
    return verdict


evaluate_decision_gates = evaluate_master_verdict


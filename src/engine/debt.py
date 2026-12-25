from __future__ import annotations

from typing import Optional, Tuple

from src.assumptions import AssumptionRegistry
from src.audit.trace import TraceCollector
from src.engine._shared import get_registry
from src.engine.pre_emi import (
    DisbursementTranche,
    calculate_monthly_pre_emi_schedule,
    load_disbursement_schedule_from_assumptions,
)
from src.models import (
    AcquisitionCostBreakdown,
    FinancingInput,
    LoanBreakdown,
    PropertyInput,
)


def compute_rbi_max_ltv(
    agreement_value_inr: float,
    macro: Optional[dict[str, float]] = None,
    assumptions: Optional[AssumptionRegistry] = None,
    trace: Optional[TraceCollector] = None,
    asset_class: str = "residential_flat",
) -> float:
    """Computes regulatory or lender-proxy maximum LTV strictly against agreement value."""
    reg = get_registry(assumptions)
    if asset_class == "commercial_shop":
        ltv_assumption = reg.get("commercial_max_ltv_pct")
        ltv = float(ltv_assumption.value)
        if trace is not None:
            trace.add(
                output_name="rbi_max_ltv_pct",
                formula="commercial_max_ltv_pct proxy for commercial property",
                inputs={"agreement_value_inr": agreement_value_inr, "asset_class": asset_class},
                result=ltv,
                assumptions=[ltv_assumption.key],
                warnings=[
                    f"Commercial shop LTV uses low-confidence proxy ({ltv*100:.0f}%); verify against lender sanction terms."
                ],
            )
        return ltv

    if asset_class == "na_plot":
        ltv_assumption = reg.get("plot_max_ltv_pct")
        ltv = float(ltv_assumption.value)
        if trace is not None:
            trace.add(
                output_name="rbi_max_ltv_pct",
                formula="plot_max_ltv_pct proxy for NA plot",
                inputs={"agreement_value_inr": agreement_value_inr, "asset_class": asset_class},
                result=ltv,
                assumptions=[ltv_assumption.key],
                warnings=[
                    f"NA plot LTV uses low-confidence proxy ({ltv*100:.0f}%); verify against lender sanction terms."
                ],
            )
        return ltv

    tier1_cap = float(reg.get_value("rbi_ltv_tier1_cap_inr"))
    tier2_cap = float(reg.get_value("rbi_ltv_tier2_cap_inr"))
    if agreement_value_inr <= tier1_cap:
        key_used = "max_ltv_upto_30l_pct"
    elif agreement_value_inr <= tier2_cap:
        key_used = "max_ltv_30l_to_75l_pct"
    else:
        key_used = "max_ltv_above_75l_pct"
    ltv = float(reg.get_value(key_used))
    if trace is not None:
        trace.add(
            output_name="rbi_max_ltv_pct",
            formula="tier lookup on agreement_value_inr per RBI LTV circular",
            inputs={"agreement_value_inr": agreement_value_inr, "asset_class": asset_class},
            result=ltv,
            assumptions=["rbi_ltv_tier1_cap_inr", "rbi_ltv_tier2_cap_inr", key_used],
        )
    return ltv


def calculate_monthly_emi(principal: float, annual_rate: float, tenure_years: int) -> float:
    """Standard fixed monthly EMI calculation (handles zero-interest linear amortization cleanly)."""
    if principal <= 0.0 or tenure_years <= 0 or annual_rate < 0.0:
        return 0.0
    n = tenure_years * 12
    if annual_rate == 0.0:
        return principal / float(n)
    r = annual_rate / 12.0
    factor = (1.0 + r) ** n
    return principal * (r * factor) / (factor - 1.0)


def build_amortization_schedule(
    loan_amount: float,
    annual_rate: float,
    tenure_years: int,
    holding_period_years: int,
    under_construction: bool = False,
    uc_months: int = 0,
    annual_prepayment_inr: float = 0.0,
    assumptions: Optional[AssumptionRegistry] = None,
    tranches: Optional[list[DisbursementTranche]] = None,
) -> Tuple[list[dict[str, float]], list[dict[str, float]], float, float, float]:
    """
    Builds exact month-by-month loan amortization schedule and aggregates by year.
    Returns: (monthly_schedule, annual_schedule, monthly_emi, monthly_pre_emi, remaining_loan_balance_H).
    """
    reg = get_registry(assumptions)
    monthly_schedule: list[dict[str, float]] = []
    annual_schedule: list[dict[str, float]] = []

    if loan_amount <= 0.0:
        for y in range(1, holding_period_years + 1):
            annual_schedule.append({
                "year": y,
                "annual_emi": 0.0,
                "interest_paid": 0.0,
                "principal_paid": 0.0,
                "closing_balance": 0.0,
            })
        return monthly_schedule, annual_schedule, 0.0, 0.0, 0.0

    monthly_rate = annual_rate / 12.0
    regular_emi = calculate_monthly_emi(loan_amount, annual_rate, tenure_years)

    pre_emi_monthly_schedule: list[float] = []
    if under_construction and uc_months > 0:
        resolved_tranches = tranches if tranches is not None else load_disbursement_schedule_from_assumptions(reg)
        pre_emi_monthly_schedule = calculate_monthly_pre_emi_schedule(
            loan_amount=loan_amount,
            annual_interest_rate=annual_rate,
            possession_months=uc_months,
            tranches=resolved_tranches,
            assumptions=reg,
        )
        avg_monthly_pre_emi = float(sum(pre_emi_monthly_schedule)) / float(uc_months)
    else:
        avg_monthly_pre_emi = 0.0

    total_months = max(holding_period_years * 12, (uc_months if under_construction else 0) + tenure_years * 12)
    current_balance = loan_amount

    post_possession_month = 0
    for m in range(1, total_months + 1):
        if under_construction and m <= uc_months:
            interest_paid = pre_emi_monthly_schedule[m - 1]
            principal_paid = 0.0
            emi_paid = interest_paid
        else:
            post_possession_month += 1
            if current_balance <= 0.0:
                interest_paid = 0.0
                principal_paid = 0.0
                emi_paid = 0.0
                current_balance = 0.0
            else:
                interest_paid = current_balance * monthly_rate
                if current_balance + interest_paid <= regular_emi:
                    principal_paid = current_balance
                    emi_paid = principal_paid + interest_paid
                    current_balance = 0.0
                else:
                    principal_paid = regular_emi - interest_paid
                    current_balance = max(0.0, current_balance - principal_paid)
                    emi_paid = regular_emi

                if annual_prepayment_inr > 0.0 and (post_possession_month % 12 == 0) and current_balance > 0.0:
                    extra_prepay = min(current_balance, float(annual_prepayment_inr))
                    principal_paid += extra_prepay
                    emi_paid += extra_prepay
                    current_balance = max(0.0, current_balance - extra_prepay)

        monthly_schedule.append({
            "month": m,
            "emi": emi_paid,
            "interest_paid": interest_paid,
            "principal_paid": principal_paid,
            "closing_balance": current_balance,
        })

    remaining_balance_H = 0.0
    for y in range(1, holding_period_years + 1):
        m_start = (y - 1) * 12
        m_end = y * 12
        year_slice = monthly_schedule[m_start:m_end]

        sum_emi = sum(row["emi"] for row in year_slice)
        sum_interest = sum(row["interest_paid"] for row in year_slice)
        sum_principal = sum(row["principal_paid"] for row in year_slice)
        closing_bal = year_slice[-1]["closing_balance"] if year_slice else 0.0

        if y == holding_period_years:
            remaining_balance_H = closing_bal

        annual_schedule.append({
            "year": y,
            "annual_emi": sum_emi,
            "interest_paid": sum_interest,
            "principal_paid": sum_principal,
            "closing_balance": closing_bal,
        })

    return monthly_schedule, annual_schedule, regular_emi, avg_monthly_pre_emi, remaining_balance_H


def compute_loan_breakdown(
    acquisition: AcquisitionCostBreakdown,
    financing_input: FinancingInput,
    property_input: PropertyInput,
    macro: Optional[dict[str, float]] = None,
    scenario_loan_rate: Optional[float] = None,
    scenario_uc_delay_months: int = 0,
    assumptions: Optional[AssumptionRegistry] = None,
    trace: Optional[TraceCollector] = None,
) -> LoanBreakdown:
    """Calculates borrowing eligibility under RBI caps and generates amortization tables."""
    reg = get_registry(assumptions)
    agreement_val = acquisition.agreement_value_inr
    rbi_max = compute_rbi_max_ltv(
        agreement_val,
        macro=macro,
        assumptions=reg,
        trace=trace,
        asset_class=getattr(property_input, "asset_class", "residential_flat"),
    )
    effective_ltv = min(financing_input.desired_ltv_pct, rbi_max)
    loan_amount = agreement_val * effective_ltv
    loan_orig_motd = loan_amount * max(0.0, financing_input.loan_origination_and_motd_pct)
    required_upfront_cash = acquisition.all_in_acquisition_cost - loan_amount + loan_orig_motd

    annual_rate = scenario_loan_rate if scenario_loan_rate is not None else financing_input.home_loan_interest_rate_pct
    is_uc = property_input.property_status == "under_construction"
    uc_months = (property_input.expected_possession_months + scenario_uc_delay_months) if is_uc else 0

    monthly_sched, annual_sched, reg_emi, pre_emi, remaining_bal_H = build_amortization_schedule(
        loan_amount=loan_amount,
        annual_rate=annual_rate,
        tenure_years=financing_input.loan_tenure_years,
        holding_period_years=financing_input.holding_period_years,
        under_construction=is_uc,
        uc_months=uc_months,
        annual_prepayment_inr=max(0.0, float(getattr(financing_input, "annual_prepayment_inr", 0.0))),
        assumptions=reg,
    )

    if trace is not None:
        trace.add(
            output_name="loan_amount_inr",
            formula="agreement_value_inr * min(desired_ltv_pct, rbi_max_ltv_pct)",
            inputs={"agreement_value_inr": agreement_val, "desired_ltv_pct": financing_input.desired_ltv_pct, "rbi_max_ltv_pct": rbi_max},
            result=loan_amount,
        )
        trace.add(
            output_name="required_upfront_cash_inr",
            formula="all_in_acquisition_cost - loan_amount + loan_origination_and_motd_inr",
            inputs={
                "all_in_acquisition_cost": acquisition.all_in_acquisition_cost,
                "loan_amount": loan_amount,
                "loan_orig_motd": loan_orig_motd,
            },
            result=required_upfront_cash,
        )
        trace.add(
            output_name="monthly_emi_inr",
            formula="P * r * (1+r)^n / ((1+r)^n - 1)",
            inputs={"principal": loan_amount, "annual_rate": annual_rate, "tenure_years": financing_input.loan_tenure_years},
            result=reg_emi,
        )
        pre_emi_warnings = (
            ["Pre-EMI calculated from default construction disbursement schedule (confidence: low; replace with bank/project tranche schedule)."]
            if is_uc
            else []
        )
        trace.add(
            output_name="monthly_pre_emi_interest_inr",
            formula="mean(loan_amount * cumulative_drawn_pct(m) * (annual_rate / 12)) over uc_months",
            inputs={"loan_amount": loan_amount, "under_construction": is_uc, "uc_months": uc_months},
            result=pre_emi,
            assumptions=["default_construction_disbursement_schedule"] if is_uc else [],
            warnings=pre_emi_warnings,
        )

    return LoanBreakdown(
        rbi_max_ltv=rbi_max,
        effective_ltv=effective_ltv,
        loan_amount=loan_amount,
        required_upfront_cash=required_upfront_cash,
        monthly_emi=reg_emi,
        monthly_pre_emi=pre_emi,
        monthly_schedule=monthly_sched,
        annual_schedule=annual_sched,
        remaining_loan_balance_H=remaining_bal_H,
        loan_origination_and_motd_inr=loan_orig_motd,
        home_loan_interest_rate_pct=annual_rate,
        loan_tenure_years=financing_input.loan_tenure_years,
        holding_period_years=financing_input.holding_period_years,
    )

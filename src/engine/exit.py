from __future__ import annotations

from typing import Optional

from src.assumptions import AssumptionRegistry
from src.audit.trace import TraceCollector
from src.engine._shared import get_registry
from src.engine.operations import _cumulative_appreciation_factor
from src.engine.tax import calculate_capital_gains_tax
from src.models import (
    AcquisitionCostBreakdown,
    ExitValuation,
    FinancingInput,
    InvestorProfile,
    LoanBreakdown,
    PropertyInput,
)


def compute_exit_valuation(
    property_input: PropertyInput,
    financing_input: FinancingInput,
    investor: InvestorProfile,
    acquisition: AcquisitionCostBreakdown,
    loan: LoanBreakdown,
    macro: Optional[dict[str, float]] = None,
    scenario_appreciation_rate: float = 0.0,
    scenario_exit_discount_pct: float = 0.0,
    assumptions: Optional[AssumptionRegistry] = None,
    trace: Optional[TraceCollector] = None,
) -> ExitValuation:
    """
    Computes holding period exit valuation, brokerage, estimated capital gains tax, and net equity proceeds.
    """
    reg = get_registry(assumptions)
    h = financing_input.holding_period_years
    agreement_val = acquisition.agreement_value_inr

    appr_factor_H = _cumulative_appreciation_factor(
        scenario_appreciation_rate,
        h,
        mean_revert=financing_input.mean_revert_appreciation_after_yr5,
        anchor_rate=financing_input.long_term_appreciation_anchor_pct,
        assumptions=reg,
    )
    terminal_gross_val = agreement_val * appr_factor_H
    exit_sale_price = terminal_gross_val * (1.0 - scenario_exit_discount_pct)

    brok_pct = float(reg.get_value("standard_resale_brokerage_pct"))
    brok_gst = float(reg.get_value("brokerage_gst_rate_pct"))
    sell_brokerage_inr = 0.0
    if property_input.sell_brokerage_enabled:
        sell_brokerage_inr = exit_sale_price * brok_pct * (1.0 + brok_gst)

    tax_cost_basis = (
        acquisition.agreement_value_inr
        + acquisition.stamp_duty_inr
        + acquisition.registration_fee_inr
        + acquisition.gst_inr
    )

    capital_gain, is_ltcg, cg_tax_inr = calculate_capital_gains_tax(
        exit_sale_price=exit_sale_price,
        sell_brokerage_inr=sell_brokerage_inr,
        tax_cost_basis=tax_cost_basis,
        holding_years=float(h),
        investor=investor,
        assumptions=reg,
        trace=trace,
    )

    remaining_loan = loan.remaining_loan_balance_H
    net_exit_proceeds = exit_sale_price - sell_brokerage_inr - remaining_loan - cg_tax_inr

    if trace is not None:
        trace.add(
            output_name="exit_sale_value_inr",
            formula="agreement_value_inr * appreciation_factor * (1 - exit_discount_pct)",
            inputs={
                "agreement_value_inr": agreement_val,
                "appreciation_factor": appr_factor_H,
                "exit_discount_pct": scenario_exit_discount_pct,
            },
            result=exit_sale_price,
        )
        trace.add(
            output_name="sale_brokerage_inr",
            formula="exit_sale_price * standard_resale_brokerage_pct * (1 + brokerage_gst_rate_pct)",
            inputs={"exit_sale_price": exit_sale_price, "enabled": property_input.sell_brokerage_enabled},
            result=sell_brokerage_inr,
            assumptions=["standard_resale_brokerage_pct", "brokerage_gst_rate_pct"] if property_input.sell_brokerage_enabled else [],
        )
        trace.add(
            output_name="loan_outstanding_at_exit_inr",
            formula="closing_loan_balance_at_holding_year_H",
            inputs={"holding_period_years": h},
            result=remaining_loan,
        )
        trace.add(
            output_name="net_exit_proceeds_inr",
            formula="exit_sale_price - sale_brokerage_inr - remaining_loan - capital_gains_tax_inr",
            inputs={
                "exit_sale_price": exit_sale_price,
                "sale_brokerage_inr": sell_brokerage_inr,
                "remaining_loan": remaining_loan,
                "cg_tax_inr": cg_tax_inr,
            },
            result=net_exit_proceeds,
        )

    return ExitValuation(
        terminal_gross_value=terminal_gross_val,
        exit_sale_price=exit_sale_price,
        sell_brokerage_inr=sell_brokerage_inr,
        tax_cost_basis=tax_cost_basis,
        capital_gain=capital_gain,
        is_ltcg=is_ltcg,
        cg_tax_inr=cg_tax_inr,
        remaining_loan_balance_H=remaining_loan,
        net_exit_proceeds=net_exit_proceeds,
    )

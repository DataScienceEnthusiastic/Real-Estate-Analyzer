from __future__ import annotations

from typing import Optional

from src.assumptions import AssumptionRegistry
from src.audit.trace import TraceCollector
from src.engine._shared import get_registry
from src.engine.tax import calculate_house_property_tax_effect, calculate_capital_gains_tax
from src.models import (
    AcquisitionCostBreakdown,
    CashFlowYear,
    FinancingInput,
    InvestorProfile,
    LoanBreakdown,
    PropertyInput,
)


def estimate_monthly_maintenance(
    area_sqft: float,
    assumptions: Optional[AssumptionRegistry] = None,
    trace: Optional[TraceCollector] = None,
) -> float:
    """Estimates monthly society maintenance using explicit default per-sqft assumption."""
    reg = get_registry(assumptions)
    rate = reg.get("default_monthly_maintenance_per_sqft")
    result = float(round(float(area_sqft) * float(rate.value)))
    if trace is not None:
        trace.add(
            output_name="monthly_maintenance_inr",
            formula="round(area_sqft * default_monthly_maintenance_per_sqft)",
            inputs={"area_sqft": area_sqft, "default_monthly_maintenance_per_sqft": rate.value},
            result=result,
            assumptions=[rate.key],
            warnings=["Maintenance is estimated using a default per-sqft assumption unless user/society charges are supplied."],
        )
    return result


def estimate_annual_property_tax(
    taxable_value: float,
    assumptions: Optional[AssumptionRegistry] = None,
    trace: Optional[TraceCollector] = None,
) -> float:
    """Proxy annual municipal property tax calculation based on configurable proxy rate."""
    reg = get_registry(assumptions)
    rate = reg.get("default_property_tax_proxy_rate")
    result = float(round(float(taxable_value) * float(rate.value)))
    if trace is not None:
        trace.add(
            output_name="annual_property_tax_inr",
            formula="round(taxable_value * default_property_tax_proxy_rate)",
            inputs={"taxable_value": taxable_value, "default_property_tax_proxy_rate": rate.value},
            result=result,
            assumptions=[rate.key],
            warnings=["Property tax is estimated using a proxy assumption, not a verified municipal formula."],
        )
    return result


def _cumulative_appreciation_factor(
    annual_rate: float,
    years: int,
    mean_revert: bool = False,
    anchor_rate: Optional[float] = None,
    assumptions: Optional[AssumptionRegistry] = None,
) -> float:
    """Computes compounded appreciation factor over `years`, with optional Year-6+ mean reversion."""
    if years <= 0:
        return 1.0
    if not mean_revert or years <= 5:
        return (1.0 + annual_rate) ** years

    reg = get_registry(assumptions)
    resolved_anchor = (
        float(anchor_rate)
        if anchor_rate is not None
        else float(reg.get_value("long_term_appreciation_anchor_pct"))
    )
    reversion_weight = float(reg.get_value("appreciation_mean_reversion_weight"))

    factor = (1.0 + annual_rate) ** 5
    for yr in range(6, years + 1):
        w = min(1.0, (yr - 5) / 5.0) * reversion_weight
        rate_yr = (1.0 - w) * annual_rate + w * resolved_anchor
        factor *= (1.0 + rate_yr)
    return factor


def _asset_terminal_value(
    agreement_val: float,
    annual_appr: float,
    years: int,
    property_input: PropertyInput,
    financing_input: FinancingInput,
    reg: AssumptionRegistry,
) -> float:
    """
    Computes terminal gross property value, splitting appreciating land share vs.
    depreciating structure share when modeling an independent house.
    """
    appr_factor = _cumulative_appreciation_factor(
        annual_appr,
        years,
        mean_revert=financing_input.mean_revert_appreciation_after_yr5,
        anchor_rate=financing_input.long_term_appreciation_anchor_pct,
        assumptions=reg,
    )
    asset_class = getattr(property_input, "asset_class", "residential_flat")
    land_share = float(getattr(property_input, "land_value_share_pct", 0.0))
    struct_depr = float(getattr(property_input, "structure_depreciation_pct", 0.0))

    if asset_class == "independent_house" and (0.0 < land_share <= 1.0) and struct_depr > 0.0:
        land_component = agreement_val * land_share * appr_factor
        structure_component = agreement_val * (1.0 - land_share) * ((1.0 - struct_depr) ** years)
        return land_component + structure_component

    return agreement_val * appr_factor


def compute_operating_cash_flows(
    property_input: PropertyInput,
    financing_input: FinancingInput,
    investor: InvestorProfile,
    acquisition: AcquisitionCostBreakdown,
    loan: LoanBreakdown,
    macro: Optional[dict[str, float]] = None,
    scenario_vacancy_months: float = 0.0,
    scenario_appreciation_rate: float = 0.0,
    scenario_uc_delay_months: int = 0,
    scenario_exit_discount_pct: float = 0.0,
    assumptions: Optional[AssumptionRegistry] = None,
    trace: Optional[TraceCollector] = None,
) -> list[CashFlowYear]:
    """
    Computes year-by-year operational cash flow, opex inflation, interest deduction, and tax impact.
    Also computes mark-to-market net realizable equity at year-end.
    """
    reg = get_registry(assumptions)
    cash_flows: list[CashFlowYear] = []
    h = financing_input.holding_period_years
    is_uc = property_input.property_status == "under_construction"
    total_uc_months = (property_input.expected_possession_months + scenario_uc_delay_months) if is_uc else 0

    asset_class = getattr(property_input, "asset_class", "residential_flat")
    base_rent = 0.0 if asset_class == "na_plot" else property_input.monthly_rent_inr
    base_maint = financing_input.monthly_society_maintenance_inr
    base_ptax = financing_input.annual_property_tax_inr

    tax_cost_basis = (
        acquisition.agreement_value_inr
        + acquisition.stamp_duty_inr
        + acquisition.registration_fee_inr
        + acquisition.gst_inr
    )

    pre_const_amort_years = int(reg.get_value("pre_construction_interest_amort_years"))
    brok_pct = float(reg.get_value("standard_resale_brokerage_pct"))
    brok_gst = float(reg.get_value("brokerage_gst_rate_pct"))

    pre_construction_interest_pool = 0.0
    pre_emi_annual_installment = 0.0
    pre_emi_amort_years_left = 0
    loss_cf_queue: list[list[float]] = []

    for t in range(1, h + 1):
        m_start = (t - 1) * 12

        if is_uc:
            uc_in_year = max(0, min(12, total_uc_months - m_start))
        else:
            uc_in_year = 0
        active_rent_months = max(0, 12 - uc_in_year)

        rent_multiplier = (1.0 + financing_input.annual_rent_escalation_pct) ** (t - 1)
        opex_multiplier = (1.0 + financing_input.cpi_inflation_pct) ** (t - 1)

        gross_annual_rent_t = (base_rent * active_rent_months) * rent_multiplier

        annual_ptax_t = base_ptax * opex_multiplier
        monthly_maint_t = base_maint * opex_multiplier

        annual_loan_row = loan.annual_schedule[t - 1]
        annual_emi_t = annual_loan_row["annual_emi"]
        annual_interest_t = annual_loan_row["interest_paid"]
        annual_principal_t = annual_loan_row["principal_paid"]
        closing_loan_bal_t = annual_loan_row["closing_balance"]

        pre_emi_amort_t = 0.0
        if is_uc and active_rent_months == 0:
            pre_construction_interest_pool += annual_interest_t
            deductible_interest_t = 0.0
        else:
            if pre_construction_interest_pool > 0.0 and pre_emi_amort_years_left == 0:
                pre_emi_annual_installment = pre_construction_interest_pool / float(pre_const_amort_years)
                pre_construction_interest_pool = 0.0
                pre_emi_amort_years_left = pre_const_amort_years
            if pre_emi_amort_years_left > 0:
                pre_emi_amort_t = pre_emi_annual_installment
                pre_emi_amort_years_left -= 1
            deductible_interest_t = annual_interest_t + pre_emi_amort_t

        if property_input.use_case == "investment_rental":
            vacancy_loss_t = gross_annual_rent_t * (scenario_vacancy_months / 12.0) if active_rent_months > 0 else 0.0
            egi_t = max(0.0, gross_annual_rent_t - vacancy_loss_t)
        else:
            vacancy_loss_t = 0.0
            egi_t = gross_annual_rent_t

        capex_reserve_t = egi_t * max(0.0, financing_input.capex_and_turnover_reserve_pct) if active_rent_months > 0 else 0.0
        opex_t = (monthly_maint_t * active_rent_months) + annual_ptax_t + capex_reserve_t
        noi_t = egi_t - opex_t

        tax_res = calculate_house_property_tax_effect(
            egi_inr=egi_t,
            annual_property_tax_inr=annual_ptax_t,
            deductible_interest_inr=deductible_interest_t,
            active_rent_months=active_rent_months,
            year_index=t,
            use_case=property_input.use_case,
            investor=investor,
            loss_cf_queue=loss_cf_queue,
            assumptions=reg,
            asset_class=asset_class,
        )
        tax_impact_t = float(tax_res["tax_impact"])
        loss_cf_used_t = float(tax_res["loss_cf_used"])

        if property_input.use_case == "investment_rental":
            net_cash_flow_t = noi_t - annual_emi_t - tax_impact_t
        else:
            net_annual_outflow_buy_t = annual_emi_t + opex_t - float(tax_res["self_use_tax_saving"])
            net_cash_flow_t = gross_annual_rent_t - net_annual_outflow_buy_t

        terminal_prop_val_t = _asset_terminal_value(
            acquisition.agreement_value_inr,
            scenario_appreciation_rate,
            t,
            property_input,
            financing_input,
            reg,
        )
        net_equity_t = max(0.0, terminal_prop_val_t - closing_loan_bal_t)

        exit_price_t = terminal_prop_val_t * (1.0 - scenario_exit_discount_pct)
        sell_brok_t = exit_price_t * brok_pct * (1.0 + brok_gst) if property_input.sell_brokerage_enabled else 0.0
        _, _, cg_tax_t = calculate_capital_gains_tax(
            exit_sale_price=exit_price_t,
            sell_brokerage_inr=sell_brok_t,
            tax_cost_basis=tax_cost_basis,
            holding_years=float(t),
            investor=investor,
            assumptions=reg,
            trace=None,
        )
        net_realizable_equity_t = exit_price_t - sell_brok_t - closing_loan_bal_t - cg_tax_t

        if t == 1 and trace is not None:
            trace.add(
                output_name="annual_rent_inr",
                formula="monthly_rent_inr * active_rent_months * (1 + escalation)^(t-1)",
                inputs={"monthly_rent_inr": base_rent, "active_rent_months": active_rent_months},
                result=gross_annual_rent_t,
            )
            trace.add(
                output_name="vacancy_loss_inr",
                formula="gross_annual_rent * (scenario_vacancy_months / 12)",
                inputs={"gross_annual_rent": gross_annual_rent_t, "scenario_vacancy_months": scenario_vacancy_months},
                result=vacancy_loss_t,
            )
            trace.add(
                output_name="annual_maintenance_inr",
                formula="monthly_society_maintenance_inr * active_rent_months * opex_multiplier",
                inputs={"monthly_maint": base_maint, "active_rent_months": active_rent_months},
                result=monthly_maint_t * active_rent_months,
            )
            trace.add(
                output_name="annual_property_tax_inr",
                formula="annual_property_tax_inr * opex_multiplier",
                inputs={"base_ptax": base_ptax, "opex_multiplier": opex_multiplier},
                result=annual_ptax_t,
            )
            trace.add(
                output_name="net_operating_income_inr",
                formula="egi - opex",
                inputs={"egi": egi_t, "opex": opex_t},
                result=noi_t,
            )
            trace.add(
                output_name="annual_cash_flow_inr",
                formula="noi - annual_emi - estimated_tax_impact",
                inputs={"noi": noi_t, "annual_emi": annual_emi_t, "estimated_tax_impact": tax_impact_t},
                result=net_cash_flow_t,
                assumptions=[
                    "rental_std_deduction_pct",
                    "interest_deduction_cap_self_occupied_inr",
                    "health_education_cess_pct",
                ],
                warnings=["House property tax impact is an estimate dependent on slab, regime, and loss carryforward assumptions."],
            )

        cash_flows.append(CashFlowYear(
            year=t,
            gross_annual_rent=gross_annual_rent_t,
            vacancy_loss=vacancy_loss_t,
            egi=egi_t,
            opex=opex_t,
            noi=noi_t,
            annual_emi=annual_emi_t,
            interest_paid=annual_interest_t,
            principal_paid=annual_principal_t,
            tax_impact=tax_impact_t,
            net_cash_flow=net_cash_flow_t,
            remaining_loan_balance=closing_loan_bal_t,
            net_equity=net_equity_t,
            net_realizable_equity=net_realizable_equity_t,
            nav=float(tax_res["nav"]),
            std_deduction=float(tax_res["std_deduction"]),
            net_hp_income=float(tax_res["net_hp_income"]),
            capex_reserve=capex_reserve_t,
            pre_emi_amort_deduction=pre_emi_amort_t,
            loss_cf_used=loss_cf_used_t,
        ))

    return cash_flows

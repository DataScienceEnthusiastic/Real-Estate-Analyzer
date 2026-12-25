from __future__ import annotations

from typing import Optional

from src.assumptions import AssumptionRegistry
from src.audit.trace import TraceCollector
from src.engine._shared import get_registry
from src.engine.tax import calculate_tds_requirement
from src.models import AcquisitionCostBreakdown, FinancingInput, PropertyInput


def compute_acquisition_costs(
    property_input: PropertyInput,
    financing_input: FinancingInput,
    macro: Optional[dict[str, float]] = None,
    assumptions: Optional[AssumptionRegistry] = None,
    trace: Optional[TraceCollector] = None,
) -> AcquisitionCostBreakdown:
    """
    Computes statutory acquisition floors, taxes, and all-in cash requirement.
    TDS is flagged for compliance but strictly excluded from all-in cost.
    """
    reg = get_registry(assumptions)
    agreement_val = float(property_input.agreement_value_inr)
    carpet_sqft = float(property_input.carpet_area_sqft)
    rr_rate_sqft = float(property_input.rr_rate_primary_sqft)

    # Statutory floor: ready reckoner market value
    rr_market_value = carpet_sqft * rr_rate_sqft
    stamp_duty_base = max(agreement_val, rr_market_value)

    # Base stamp duty by jurisdiction
    urban_jurisdictions = {"PMC", "PCMC", "Cantonment"}
    if property_input.jurisdiction in urban_jurisdictions:
        sd_rate_key = "stamp_duty_urban_male_pct"
    else:
        sd_rate_key = "stamp_duty_rural_male_pct"
    base_sd_rate = float(reg.get_value(sd_rate_key))

    # Ownership rebate (sole female, joint female, or 50:50 male-female split) — residential property only
    asset_class = getattr(property_input, "asset_class", "residential_flat")
    rebate = 0.0
    sd_warnings: list[str] = []
    female_rebate = float(reg.get_value("stamp_duty_female_rebate_pct"))
    is_residential_rebate_eligible = asset_class in {"residential_flat", "independent_house"}
    if is_residential_rebate_eligible:
        if property_input.buyer_ownership in {"sole_female", "female_joint"}:
            rebate = female_rebate
        elif property_input.buyer_ownership == "male_female_50_50":
            rebate = female_rebate * 0.5
    else:
        sd_warnings.append(
            f"Maharashtra 1% female stamp-duty rebate applies only to residential property (0% rebate applied for '{asset_class}')."
        )

    effective_sd_rate = max(0.0, base_sd_rate - rebate)
    stamp_duty_inr = stamp_duty_base * effective_sd_rate

    # Registration fee capped at statutory ceiling
    reg_fee_pct = float(reg.get_value("registration_fee_pct"))
    reg_fee_cap = float(reg.get_value("registration_fee_cap_inr"))
    raw_reg_fee = stamp_duty_base * reg_fee_pct
    registration_fee_inr = min(raw_reg_fee, reg_fee_cap)

    # GST for under-construction units
    gst_inr = 0.0
    gst_rate = 0.0
    is_affordable_gst = False
    gst_assumptions_used: list[str] = []
    gst_warnings: list[str] = []
    if property_input.property_status == "under_construction":
        if asset_class == "na_plot":
            gst_rate = 0.0
            gst_inr = 0.0
            is_affordable_gst = False
            gst_warnings.append("Under-construction GST is 0% for open NA land plots.")
        elif asset_class == "commercial_shop":
            gst_rate = float(reg.get_value("gst_uc_commercial_pct"))
            gst_inr = agreement_val * gst_rate
            is_affordable_gst = False
            gst_assumptions_used = ["gst_uc_commercial_pct"]
        else:
            aff_price_cap = float(reg.get_value("gst_uc_affordable_price_cap_inr"))
            aff_carpet_cap = float(reg.get_value("gst_uc_affordable_carpet_cap_sqft"))
            is_affordable_gst = (agreement_val <= aff_price_cap) and (carpet_sqft <= aff_carpet_cap)
            gst_key = "gst_uc_affordable_pct" if is_affordable_gst else "gst_uc_non_affordable_pct"
            gst_rate = float(reg.get_value(gst_key))
            gst_inr = agreement_val * gst_rate
            gst_assumptions_used = ["gst_uc_affordable_price_cap_inr", "gst_uc_affordable_carpet_cap_sqft", gst_key]

    # Brokerage + GST on brokerage
    buy_brokerage_inr = 0.0
    brok_pct = float(reg.get_value("standard_resale_brokerage_pct"))
    brok_gst = float(reg.get_value("brokerage_gst_rate_pct"))
    if property_input.brokerage_enabled:
        buy_brokerage_inr = agreement_val * brok_pct * (1.0 + brok_gst)

    # All-in acquisition cost
    interiors = float(financing_input.interiors_and_misc_inr)
    all_in_acquisition_cost = (
        agreement_val
        + stamp_duty_inr
        + registration_fee_inr
        + gst_inr
        + buy_brokerage_inr
        + interiors
    )

    # Section 194-IA / 393(1) TDS compliance flag
    tds_applicable, tds_amount_inr = calculate_tds_requirement(
        stamp_duty_base=stamp_duty_base,
        assumptions=reg,
        trace=trace,
    )

    if trace is not None:
        trace.add(
            output_name="rr_market_value_inr",
            formula="carpet_area_sqft * rr_rate_primary_sqft",
            inputs={"carpet_area_sqft": carpet_sqft, "rr_rate_primary_sqft": rr_rate_sqft},
            result=rr_market_value,
        )
        trace.add(
            output_name="stamp_duty_base_inr",
            formula="max(agreement_value_inr, rr_market_value_inr)",
            inputs={"agreement_value_inr": agreement_val, "rr_market_value_inr": rr_market_value},
            result=stamp_duty_base,
        )
        trace.add(
            output_name="stamp_duty_inr",
            formula="stamp_duty_base * max(0, base_sd_rate - ownership_rebate)",
            inputs={"stamp_duty_base": stamp_duty_base, "effective_sd_rate": effective_sd_rate, "asset_class": asset_class},
            result=stamp_duty_inr,
            assumptions=[sd_rate_key, "stamp_duty_female_rebate_pct"] if is_residential_rebate_eligible else [sd_rate_key],
            warnings=sd_warnings,
        )
        trace.add(
            output_name="registration_fee_inr",
            formula="min(stamp_duty_base * registration_fee_pct, registration_fee_cap_inr)",
            inputs={"stamp_duty_base": stamp_duty_base, "raw_reg_fee": raw_reg_fee, "cap": reg_fee_cap},
            result=registration_fee_inr,
            assumptions=["registration_fee_pct", "registration_fee_cap_inr"],
        )
        trace.add(
            output_name="gst_inr",
            formula="agreement_value_inr * gst_rate if under_construction else 0.0",
            inputs={"agreement_value_inr": agreement_val, "gst_rate": gst_rate, "status": property_input.property_status, "asset_class": asset_class},
            result=gst_inr,
            assumptions=gst_assumptions_used,
            warnings=gst_warnings,
        )
        trace.add(
            output_name="buy_brokerage_inr",
            formula="agreement_value_inr * standard_resale_brokerage_pct * (1 + brokerage_gst_rate_pct)",
            inputs={"agreement_value_inr": agreement_val, "brokerage_enabled": property_input.brokerage_enabled},
            result=buy_brokerage_inr,
            assumptions=["standard_resale_brokerage_pct", "brokerage_gst_rate_pct"] if property_input.brokerage_enabled else [],
        )
        trace.add(
            output_name="all_in_acquisition_cost_inr",
            formula="agreement_val + stamp_duty + registration + gst + buy_brokerage + interiors",
            inputs={
                "agreement_val": agreement_val,
                "stamp_duty_inr": stamp_duty_inr,
                "registration_fee_inr": registration_fee_inr,
                "gst_inr": gst_inr,
                "buy_brokerage_inr": buy_brokerage_inr,
                "interiors": interiors,
            },
            result=all_in_acquisition_cost,
        )

    return AcquisitionCostBreakdown(
        agreement_value_inr=agreement_val,
        rr_market_value=rr_market_value,
        stamp_duty_base=stamp_duty_base,
        stamp_duty_inr=stamp_duty_inr,
        effective_stamp_duty_pct=effective_sd_rate,
        registration_fee_inr=registration_fee_inr,
        gst_inr=gst_inr,
        gst_rate=gst_rate,
        is_affordable_gst=is_affordable_gst,
        buy_brokerage_inr=buy_brokerage_inr,
        interiors_and_misc_inr=interiors,
        all_in_acquisition_cost=all_in_acquisition_cost,
        tds_applicable=tds_applicable,
        tds_amount_inr=tds_amount_inr,
    )

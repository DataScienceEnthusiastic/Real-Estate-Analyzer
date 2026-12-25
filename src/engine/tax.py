from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

from src.assumptions import AssumptionRegistry
from src.audit.trace import TraceCollector
from src.engine._shared import get_registry
from src.models import InvestorProfile


@dataclass(frozen=True)
class TaxEstimateResult:
    """Structured tax estimate payload carrying mandatory disclaimers and rule metadata."""

    estimated_tax_impact_inr: float
    tax_rule_set_name: str
    tax_rule_set_financial_year: str
    warnings: list[str]


def get_tax_rule_metadata(assumptions: Optional[AssumptionRegistry] = None) -> dict[str, str]:
    reg = get_registry(assumptions)
    return {
        "tax_rule_set_name": str(reg.get_value("tax_rule_set_name")),
        "tax_rule_set_financial_year": str(reg.get_value("tax_rule_set_financial_year")),
    }


def compute_tax_multiplier(
    investor: InvestorProfile,
    assumptions: Optional[AssumptionRegistry] = None,
) -> float:
    """Combined surcharge and Health & Education Cess multiplier."""
    reg = get_registry(assumptions)
    cess = float(reg.get_value("health_education_cess_pct"))
    return (1.0 + max(0.0, investor.surcharge_rate_pct)) * (1.0 + cess)


_investor_tax_multiplier = compute_tax_multiplier


def collect_tax_warnings(
    investor: InvestorProfile,
    holding_period_years: int,
    use_case: str,
    assumptions: Optional[AssumptionRegistry] = None,
    asset_class: str = "residential_flat",
) -> list[str]:
    """Generates explicit user warnings whenever tax rules rely on low-confidence or boundary assumptions."""
    reg = get_registry(assumptions)
    warnings: list[str] = ["Tax outputs represent Estimated tax impact, not Exact tax payable."]

    if asset_class == "commercial_shop":
        warnings.append(
            "Commercial shop selected: business/commercial rental income, depreciation, and GST ITC rules differ from residential Section 24 assumptions; verify with a CA."
        )
    elif asset_class == "na_plot":
        warnings.append(
            "NA plot selected: unbuilt land is ineligible for Section 24(b) house-property interest deductions; verify capital-gains and cost-of-improvement treatment with a CA."
        )

    tax_low_conf = [
        a.key for a in reg.low_confidence_items() if a.category == "tax"
    ]
    if tax_low_conf:
        warnings.append(
            f"Some tax parameters ({', '.join(tax_low_conf)}) are marked low confidence and require CA verification."
        )

    ltcg_years = float(reg.get_value("ltcg_holding_threshold_years"))
    if abs(float(holding_period_years) - ltcg_years) <= 0.5:
        warnings.append(
            f"Holding period ({holding_period_years} yrs) is close to the {ltcg_years:.1f}-year STCG/LTCG cutoff."
        )

    if use_case not in {"investment_rental", "self_use"}:
        warnings.append(f"Property use type '{use_case}' is non-standard for Section 24 tax treatment.")

    if investor.marginal_tax_slab_pct is None or investor.marginal_tax_slab_pct == 0.0:
        warnings.append("Marginal tax slab is 0% or not differentiated across future income progression.")

    return warnings


def calculate_tds_requirement(
    stamp_duty_base: float,
    assumptions: Optional[AssumptionRegistry] = None,
    trace: Optional[TraceCollector] = None,
) -> Tuple[bool, float]:
    """Computes Section 194-IA / 393(1) TDS applicability and deduction amount."""
    reg = get_registry(assumptions)
    tds_threshold = float(reg.get_value("tds_property_threshold_inr"))
    tds_rate = float(reg.get_value("tds_property_rate_pct"))
    tds_applicable = stamp_duty_base >= tds_threshold
    tds_amount_inr = stamp_duty_base * tds_rate if tds_applicable else 0.0

    if trace is not None:
        trace.add(
            output_name="tds_amount_inr",
            formula="stamp_duty_base * tds_property_rate_pct if stamp_duty_base >= tds_property_threshold_inr else 0",
            inputs={"stamp_duty_base": stamp_duty_base, "tds_applicable": tds_applicable},
            result=tds_amount_inr,
            assumptions=["tds_property_threshold_inr", "tds_property_rate_pct"],
        )

    return tds_applicable, tds_amount_inr


def calculate_house_property_tax_effect(
    egi_inr: float,
    annual_property_tax_inr: float,
    deductible_interest_inr: float,
    active_rent_months: int,
    year_index: int,
    use_case: str,
    investor: InvestorProfile,
    loss_cf_queue: list[list[float]],
    assumptions: Optional[AssumptionRegistry] = None,
    asset_class: str = "residential_flat",
) -> dict[str, Any]:
    """
    Computes estimated Section 24(a) / 24(b) / 71B annual house property tax impact.
    Preserves New vs Old regime behavior without inventing rules.
    """
    if asset_class == "na_plot":
        return {
            "nav": 0.0,
            "std_deduction": 0.0,
            "net_hp_income": 0.0,
            "tax_impact": 0.0,
            "loss_cf_used": 0.0,
            "self_use_tax_saving": 0.0,
        }

    reg = get_registry(assumptions)
    tax_mult = compute_tax_multiplier(investor, assumptions=reg)
    rental_std_deduction_pct = float(reg.get_value("rental_std_deduction_pct"))
    self_occupied_int_cap = float(reg.get_value("interest_deduction_cap_self_occupied_inr"))
    loss_cf_years = int(reg.get_value("hp_loss_carryforward_years"))

    loss_cf_used = 0.0
    if use_case == "investment_rental":
        nav = max(0.0, egi_inr - annual_property_tax_inr) if active_rent_months > 0 else 0.0
        std_deduction = nav * rental_std_deduction_pct
        net_hp_income = (nav - std_deduction - deductible_interest_inr) if active_rent_months > 0 else 0.0

        if investor.tax_regime == "new":
            tax_impact = max(0.0, net_hp_income) * investor.marginal_tax_slab_pct * tax_mult
        else:
            pruned_queue = [item for item in loss_cf_queue if item[0] >= year_index and item[1] > 0.0]
            loss_cf_queue[:] = pruned_queue
            if net_hp_income > 0.0 and loss_cf_queue:
                remaining_profit = net_hp_income
                for item in loss_cf_queue:
                    if remaining_profit <= 0.0:
                        break
                    absorbed = min(remaining_profit, item[1])
                    item[1] -= absorbed
                    remaining_profit -= absorbed
                    loss_cf_used += absorbed
                tax_impact = remaining_profit * investor.marginal_tax_slab_pct * tax_mult
            else:
                taxable_adj = max(-self_occupied_int_cap, net_hp_income)
                tax_impact = taxable_adj * investor.marginal_tax_slab_pct * tax_mult
                unabsorbed_loss = max(0.0, -(net_hp_income - taxable_adj))
                if unabsorbed_loss > 0.0:
                    loss_cf_queue.append([year_index + loss_cf_years, unabsorbed_loss])

        return {
            "nav": nav,
            "std_deduction": std_deduction,
            "net_hp_income": net_hp_income,
            "tax_impact": tax_impact,
            "loss_cf_used": loss_cf_used,
            "self_use_tax_saving": 0.0,
        }

    if investor.tax_regime == "old" and active_rent_months > 0:
        self_use_tax_saving = min(deductible_interest_inr, self_occupied_int_cap) * investor.marginal_tax_slab_pct * tax_mult
    else:
        self_use_tax_saving = 0.0

    return {
        "nav": 0.0,
        "std_deduction": 0.0,
        "net_hp_income": -deductible_interest_inr,
        "tax_impact": -self_use_tax_saving,
        "loss_cf_used": 0.0,
        "self_use_tax_saving": self_use_tax_saving,
    }


def calculate_capital_gains_tax(
    exit_sale_price: float,
    sell_brokerage_inr: float,
    tax_cost_basis: float,
    holding_years: float,
    investor: InvestorProfile,
    assumptions: Optional[AssumptionRegistry] = None,
    trace: Optional[TraceCollector] = None,
) -> Tuple[float, bool, float]:
    """Computes estimated capital gain, LTCG flag, and estimated capital gains tax."""
    reg = get_registry(assumptions)
    tax_mult = compute_tax_multiplier(investor, assumptions=reg)
    capital_gain = max(0.0, exit_sale_price - sell_brokerage_inr - tax_cost_basis)
    ltcg_threshold_yrs = float(reg.get_value("ltcg_holding_threshold_years"))
    ltcg_rate = float(reg.get_value("ltcg_tax_rate_post_july2024_pct"))
    is_ltcg = holding_years > ltcg_threshold_yrs
    if is_ltcg:
        cg_tax_inr = capital_gain * ltcg_rate * tax_mult
    else:
        cg_tax_inr = capital_gain * investor.marginal_tax_slab_pct * tax_mult

    if trace is not None:
        trace.add(
            output_name="capital_gains_tax_inr",
            formula="max(0, exit_sale_price - sale_brokerage - tax_cost_basis) * cg_rate * tax_multiplier",
            inputs={"capital_gain": capital_gain, "is_ltcg": is_ltcg, "holding_years": holding_years},
            result=cg_tax_inr,
            assumptions=["ltcg_holding_threshold_years", "ltcg_tax_rate_post_july2024_pct", "health_education_cess_pct"],
            warnings=["Estimated capital gains tax impact; excludes indexation grandfathering or Sec 54 exemptions."],
        )

    return capital_gain, is_ltcg, cg_tax_inr

from __future__ import annotations

import pytest

from src.assumptions import load_default_assumption_registry
from src.engine.tax import (
    calculate_capital_gains_tax,
    calculate_house_property_tax_effect,
    calculate_tds_requirement,
    collect_tax_warnings,
    get_tax_rule_metadata,
)
from src.models import InvestorProfile


def test_tax_rule_metadata_reads_from_registry() -> None:
    reg = load_default_assumption_registry()
    meta = get_tax_rule_metadata(reg)
    assert meta["tax_rule_set_name"] == "India Income-tax Act Post-July-2024 Baseline"
    assert meta["tax_rule_set_financial_year"] == "FY2026-27"


def test_tds_requirement_triggers_only_at_or_above_threshold() -> None:
    reg = load_default_assumption_registry()
    below_app, below_amt = calculate_tds_requirement(4_999_999.0, assumptions=reg)
    above_app, above_amt = calculate_tds_requirement(5_000_000.0, assumptions=reg)
    assert below_app is False and below_amt == 0.0
    assert above_app is True and above_amt == pytest.approx(50_000.0)


def test_capital_gains_stcg_vs_ltcg_cutoff() -> None:
    reg = load_default_assumption_registry()
    inv = InvestorProfile(200_000.0, 50_000.0, 0.0, 4_000_000.0, marginal_tax_slab_pct=0.30, surcharge_rate_pct=0.0)
    _, is_ltcg_2, tax_2 = calculate_capital_gains_tax(12_000_000.0, 0.0, 10_000_000.0, 2.0, inv, assumptions=reg)
    _, is_ltcg_3, tax_3 = calculate_capital_gains_tax(12_000_000.0, 0.0, 10_000_000.0, 3.0, inv, assumptions=reg)
    assert is_ltcg_2 is False
    assert is_ltcg_3 is True
    assert tax_2 == pytest.approx(2_000_000.0 * 0.30 * 1.04)
    assert tax_3 == pytest.approx(2_000_000.0 * 0.125 * 1.04)


def test_collect_tax_warnings_near_boundary_and_low_conf() -> None:
    reg = load_default_assumption_registry()
    inv = InvestorProfile(200_000.0, 50_000.0, 0.0, 4_000_000.0, marginal_tax_slab_pct=0.0)
    warnings = collect_tax_warnings(inv, holding_period_years=2, use_case="investment_rental", assumptions=reg)
    combined = " | ".join(warnings)
    assert "Estimated tax impact" in combined
    assert "low confidence" in combined
    assert "cutoff" in combined
    assert "0%" in combined


def test_house_property_old_vs_new_regime_loss_treatment() -> None:
    reg = load_default_assumption_registry()
    inv_new = InvestorProfile(250_000.0, 50_000.0, 0.0, 4_000_000.0, marginal_tax_slab_pct=0.30, tax_regime="new")
    inv_old = InvestorProfile(250_000.0, 50_000.0, 0.0, 4_000_000.0, marginal_tax_slab_pct=0.30, tax_regime="old")

    res_new = calculate_house_property_tax_effect(
        egi_inr=300_000.0, annual_property_tax_inr=20_000.0, deductible_interest_inr=600_000.0,
        active_rent_months=12, year_index=1, use_case="investment_rental",
        investor=inv_new, loss_cf_queue=[], assumptions=reg,
    )
    loss_q: list[list[float]] = []
    res_old = calculate_house_property_tax_effect(
        egi_inr=300_000.0, annual_property_tax_inr=20_000.0, deductible_interest_inr=600_000.0,
        active_rent_months=12, year_index=1, use_case="investment_rental",
        investor=inv_old, loss_cf_queue=loss_q, assumptions=reg,
    )
    assert res_new["tax_impact"] == 0.0
    assert res_old["tax_impact"] < 0.0
    assert len(loss_q) == 1

from __future__ import annotations

from dataclasses import replace
import pytest

from src.assumptions import load_underwriting_profile
from src.audit.trace import TraceCollector
from src.data_loader import get_property_market_defaults, load_macro_constants
from src.decision_gates import evaluate_decision_gates, evaluate_master_verdict
from src.engine.underwriting import run_full_underwriting_matrix
from src.models import FinancingInput, InvestorProfile


def test_decision_gates_use_underwriting_profile_and_emit_trace() -> None:
    macro = load_macro_constants()
    prop = get_property_market_defaults("411045", "Baner/Balewadi", "2_BHK")
    fin = FinancingInput(holding_period_years=10, desired_ltv_pct=0.75)
    inv = InvestorProfile(250_000.0, 60_000.0, 0.0, 6_000_000.0)
    matrix = run_full_underwriting_matrix(prop, fin, inv, macro)

    trace = TraceCollector()
    profile = load_underwriting_profile("moderate")
    verdict = evaluate_decision_gates(inv, prop, fin, matrix, underwriting_profile=profile, trace=trace)
    assert verdict.status in {"GO", "CAUTION", "NO-GO"}
    verdict_traces = trace.by_output("decision_verdict")
    assert len(verdict_traces) == 1
    assert verdict_traces[0].result == verdict.status


def test_custom_underwriting_profile_alters_verdict() -> None:
    macro = load_macro_constants()
    prop = replace(get_property_market_defaults("411045", "Baner/Balewadi", "2_BHK"), monthly_rent_inr=30_000.0)
    fin = FinancingInput(holding_period_years=10, desired_ltv_pct=0.75)
    inv = InvestorProfile(250_000.0, 60_000.0, 0.0, 6_000_000.0)
    matrix = run_full_underwriting_matrix(prop, fin, inv, macro)

    strict_profile = dict(load_underwriting_profile("moderate"))
    strict_profile["max_foir_warn"] = 0.25  # Trigger FAIL on EMI > 25% of income
    verdict = evaluate_master_verdict(inv, prop, fin, matrix, underwriting_profile=strict_profile)
    assert verdict.gates[0].status == "FAIL"
    assert verdict.status == "NO-GO"

from __future__ import annotations

import pytest

from src.assumptions import load_default_assumption_registry
from src.audit.trace import TraceCollector
from src.engine.pre_emi import (
    DisbursementTranche,
    calculate_monthly_pre_emi_schedule,
    calculate_pre_emi_interest,
)


def test_tranche_percentages_must_sum_to_one() -> None:
    bad_tranches = [
        DisbursementTranche(month=0, percentage=0.40, label="booking"),
        DisbursementTranche(month=12, percentage=0.40, label="structure"),
    ]
    with pytest.raises(ValueError, match="sum to 1.0"):
        calculate_pre_emi_interest(
            loan_amount=5_000_000.0,
            annual_interest_rate=0.08,
            possession_months=24,
            tranches=bad_tranches,
        )


def test_empty_tranches_raises_error() -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        calculate_pre_emi_interest(
            loan_amount=5_000_000.0,
            annual_interest_rate=0.08,
            possession_months=24,
            tranches=[],
        )


def test_interest_is_calculated_only_on_drawn_balance() -> None:
    tranches = [
        DisbursementTranche(month=0, percentage=0.20, label="booking"),
        DisbursementTranche(month=6, percentage=0.80, label="completion"),
    ]
    # First 6 months draw 20%, remaining 6 months draw 100% at 12%/yr (1%/mo) on INR 10L
    schedule = calculate_monthly_pre_emi_schedule(
        loan_amount=1_000_000.0,
        annual_interest_rate=0.12,
        possession_months=12,
        tranches=tranches,
    )
    assert len(schedule) == 12
    assert schedule[0] == pytest.approx(2_000.0)
    assert schedule[5] == pytest.approx(2_000.0)
    assert schedule[6] == pytest.approx(10_000.0)
    assert sum(schedule) == pytest.approx(72_000.0)


def test_longer_possession_period_increases_total_pre_emi_interest() -> None:
    short = calculate_pre_emi_interest(loan_amount=5_000_000.0, annual_interest_rate=0.085, possession_months=18)
    longer = calculate_pre_emi_interest(loan_amount=5_000_000.0, annual_interest_rate=0.085, possession_months=36)
    assert longer > short


def test_default_schedule_emits_low_confidence_warning_in_trace() -> None:
    reg = load_default_assumption_registry()
    trace = TraceCollector()
    total = calculate_pre_emi_interest(
        loan_amount=5_000_000.0,
        annual_interest_rate=0.085,
        possession_months=24,
        assumptions=reg,
        trace=trace,
    )
    assert total > 0.0
    entries = trace.by_output("total_pre_emi_interest_inr")
    assert len(entries) == 1
    assert "default_construction_disbursement_schedule" in entries[0].assumptions
    assert any("low-confidence placeholder" in w for w in entries[0].warnings)

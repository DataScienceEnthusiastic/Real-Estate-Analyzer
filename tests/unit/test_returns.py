from __future__ import annotations

from datetime import date
import pytest

from src.engine.cashflow_ledger import CashFlowEvent, CashFlowLedger
from src.engine.returns import calculate_equity_irr, calculate_npv, calculate_xirr


def test_annual_irr_known_cashflows() -> None:
    # -100 upfront, +121 after 2 years -> 10.0% annual return
    irr = calculate_equity_irr([-100.0, 0.0, 121.0])
    assert irr == pytest.approx(10.0, abs=1e-4)


def test_npv_at_known_discount_rate() -> None:
    npv = calculate_npv([-100.0, 110.0], discount_rate=0.10)
    assert npv == pytest.approx(0.0, abs=1e-6)


def test_xirr_known_dated_cashflows() -> None:
    events = [
        CashFlowEvent(date=date(2025, 1, 1), amount=-100_000.0, category="down_payment", description="Initial"),
        CashFlowEvent(date=date(2026, 1, 1), amount=112_000.0, category="sale_proceeds", description="Exit"),
    ]
    xirr = calculate_xirr(events)
    assert xirr == pytest.approx(12.0, abs=1e-3)


def test_xirr_returns_none_without_sign_change() -> None:
    events = [
        CashFlowEvent(date=date(2025, 1, 1), amount=-100.0, category="down_payment", description="Outflow 1"),
        CashFlowEvent(date=date(2026, 1, 1), amount=-50.0, category="emi", description="Outflow 2"),
    ]
    assert calculate_xirr(events) is None


def test_cashflow_ledger_aggregations() -> None:
    ledger = CashFlowLedger()
    ledger.add(CashFlowEvent(date=date(2026, 4, 1), amount=-1000.0, category="down_payment", description="DP"))
    ledger.add(CashFlowEvent(date=date(2026, 5, 1), amount=200.0, category="rent", description="May rent"))
    ledger.add(CashFlowEvent(date=date(2027, 5, 1), amount=1200.0, category="sale_proceeds", description="Exit"))

    assert ledger.total() == pytest.approx(400.0)
    assert ledger.by_category()["rent"] == pytest.approx(200.0)
    assert ledger.by_year()[2026] == pytest.approx(-800.0)
    assert ledger.by_month()["2027-05"] == pytest.approx(1200.0)

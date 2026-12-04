from __future__ import annotations

from typing import TYPE_CHECKING, Optional
from scipy.optimize import brentq

if TYPE_CHECKING:
    from src.engine.cashflow_ledger import CashFlowEvent


def calculate_equity_irr(cash_flows: list[float]) -> Optional[float]:
    """
    Computes exact Equity IRR using Brent's method on NPV(r) = 0.
    Returns None if no root exists or all cash flows share the same sign.
    """
    if not cash_flows or len(cash_flows) < 2:
        return None

    has_negative = any(cf < 0.0 for cf in cash_flows)
    has_positive = any(cf > 0.0 for cf in cash_flows)
    if not (has_negative and has_positive):
        return None

    def npv_func(r: float) -> float:
        total = 0.0
        for i, cf in enumerate(cash_flows):
            total += cf / ((1.0 + r) ** i)
        return total

    try:
        f_low = npv_func(-0.95)
        f_high = npv_func(10.0)
        if f_low * f_high > 0:
            f_low = npv_func(-0.50)
            f_high = npv_func(2.0)
            if f_low * f_high > 0:
                return None
            root = brentq(npv_func, -0.50, 2.0, maxiter=200)
        else:
            root = brentq(npv_func, -0.95, 10.0, maxiter=200)
        return float(root * 100.0)
    except (ValueError, RuntimeError):
        return None


def calculate_xirr(events: list[CashFlowEvent]) -> Optional[float]:
    """
    Computes annualized dated XIRR (returned in percentage points, e.g. 12.0 for 12%).
    Uses actual day counts (365-day year basis). Returns None if no sign change or root exists.
    """
    if not events or len(events) < 2:
        return None

    has_negative = any(e.amount < 0.0 for e in events)
    has_positive = any(e.amount > 0.0 for e in events)
    if not (has_negative and has_positive):
        return None

    t0 = min(e.date for e in events)
    if all(e.date == t0 for e in events):
        return None

    year_fractions = [((e.date - t0).days / 365.0, float(e.amount)) for e in events]

    def xnpv(rate: float) -> float:
        base = 1.0 + rate
        if base <= 0.0:
            return float("inf")
        return sum(amt / (base ** t) for t, amt in year_fractions)

    try:
        brackets = [(-0.50, 2.0), (-0.90, 5.0), (-0.98, 20.0)]
        for low, high in brackets:
            f_low = xnpv(low)
            f_high = xnpv(high)
            if f_low * f_high <= 0.0:
                root = brentq(xnpv, low, high, maxiter=200)
                return float(root * 100.0)
        return None
    except (ValueError, RuntimeError, OverflowError):
        return None


def calculate_npv(cash_flows: list[float], discount_rate: float) -> float:
    """Computes present value of annual cash flows discounted at a fractional annual discount rate."""
    return sum(cf / ((1.0 + discount_rate) ** idx) for idx, cf in enumerate(cash_flows))

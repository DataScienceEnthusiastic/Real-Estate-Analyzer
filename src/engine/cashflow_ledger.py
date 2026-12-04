from __future__ import annotations

import calendar
from dataclasses import dataclass, field
from datetime import date
from typing import Literal, Optional

from src.models import CashFlowYear, ExitValuation, LoanBreakdown

CashFlowCategory = Literal[
    "purchase_price",
    "stamp_duty",
    "registration",
    "gst",
    "brokerage_buy",
    "interiors",
    "loan_disbursement",
    "down_payment",
    "emi",
    "pre_emi",
    "rent",
    "vacancy_loss",
    "maintenance",
    "property_tax",
    "repairs",
    "capex",
    "tenant_brokerage",
    "tax_saving",
    "tax_payment",
    "sale_proceeds",
    "sale_brokerage",
    "loan_payoff",
    "capital_gains_tax",
    "other",
]


@dataclass(frozen=True)
class CashFlowEvent:
    """Single dated cash-flow line item (outflows negative, inflows positive)."""

    date: date
    amount: float
    category: CashFlowCategory
    description: str


@dataclass
class CashFlowLedger:
    """Dated audit ledger reconciling investor cash flows across the holding period."""

    events: list[CashFlowEvent] = field(default_factory=list)

    def add(self, event: CashFlowEvent) -> None:
        self.events.append(event)

    def total(self) -> float:
        return sum(e.amount for e in self.events)

    def by_category(self) -> dict[str, float]:
        totals: dict[str, float] = {}
        for event in self.events:
            totals[event.category] = totals.get(event.category, 0.0) + event.amount
        return totals

    def by_year(self) -> dict[int, float]:
        totals: dict[int, float] = {}
        for event in self.events:
            yr = event.date.year
            totals[yr] = totals.get(yr, 0.0) + event.amount
        return totals

    def by_month(self) -> dict[str, float]:
        totals: dict[str, float] = {}
        for event in self.events:
            key = event.date.strftime("%Y-%m")
            totals[key] = totals.get(key, 0.0) + event.amount
        return totals


def _add_months(anchor: date, months: int) -> date:
    total_months = (anchor.year * 12 + (anchor.month - 1)) + months
    year = total_months // 12
    month = (total_months % 12) + 1
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, min(anchor.day, last_day))


def build_underwriting_cashflow_ledger(
    loan: LoanBreakdown,
    annual_cash_flows: list[CashFlowYear],
    exit_valuation: ExitValuation,
    holding_period_years: int,
    start_date: Optional[date] = None,
) -> CashFlowLedger:
    """
    Constructs a dated monthly/exit CashFlowLedger whose net sum reconciles exactly
    with the underwriting equity cash flow vector without double-counting loan principal
    against gross purchase price.
    """
    anchor = start_date or date(2026, 4, 1)
    ledger = CashFlowLedger()

    ledger.add(
        CashFlowEvent(
            date=anchor,
            amount=-float(loan.required_upfront_cash),
            category="down_payment",
            description="Net upfront investor equity (all-in acquisition cost minus sanctioned loan plus origination)",
        )
    )

    for year_cf in annual_cash_flows:
        y = year_cf.year
        monthly_egi = year_cf.egi / 12.0
        monthly_opex = year_cf.opex / 12.0
        for m_offset in range(1, 13):
            global_month = (y - 1) * 12 + m_offset
            ev_date = _add_months(anchor, global_month)
            if monthly_egi != 0.0:
                ledger.add(
                    CashFlowEvent(
                        date=ev_date,
                        amount=monthly_egi,
                        category="rent",
                        description=f"Year {y} Month {m_offset} effective rental/imputed inflow",
                    )
                )
            if monthly_opex != 0.0:
                ledger.add(
                    CashFlowEvent(
                        date=ev_date,
                        amount=-monthly_opex,
                        category="maintenance",
                        description=f"Year {y} Month {m_offset} operating expenses",
                    )
                )
            if global_month <= len(loan.monthly_schedule):
                m_row = loan.monthly_schedule[global_month - 1]
                emi_val = float(m_row["emi"])
                is_pre_emi_month = float(m_row["principal_paid"]) == 0.0 and emi_val > 0.0
                if emi_val != 0.0:
                    ledger.add(
                        CashFlowEvent(
                            date=ev_date,
                            amount=-emi_val,
                            category="pre_emi" if is_pre_emi_month else "emi",
                            description=f"Year {y} Month {m_offset} {'Pre-EMI' if is_pre_emi_month else 'EMI'} outflow",
                        )
                    )

        year_end_date = _add_months(anchor, y * 12)
        if year_cf.tax_impact != 0.0:
            ledger.add(
                CashFlowEvent(
                    date=year_end_date,
                    amount=-float(year_cf.tax_impact),
                    category="tax_payment" if year_cf.tax_impact > 0.0 else "tax_saving",
                    description=f"Year {y} estimated house-property tax impact",
                )
            )

    exit_date = _add_months(anchor, holding_period_years * 12)
    ledger.add(
        CashFlowEvent(
            date=exit_date,
            amount=float(exit_valuation.exit_sale_price),
            category="sale_proceeds",
            description="Estimated gross property exit sale proceeds",
        )
    )
    if exit_valuation.sell_brokerage_inr != 0.0:
        ledger.add(
            CashFlowEvent(
                date=exit_date,
                amount=-float(exit_valuation.sell_brokerage_inr),
                category="sale_brokerage",
                description="Estimated exit brokerage + GST",
            )
        )
    if exit_valuation.remaining_loan_balance_H != 0.0:
        ledger.add(
            CashFlowEvent(
                date=exit_date,
                amount=-float(exit_valuation.remaining_loan_balance_H),
                category="loan_payoff",
                description="Outstanding loan principal payoff at exit",
            )
        )
    if exit_valuation.cg_tax_inr != 0.0:
        ledger.add(
            CashFlowEvent(
                date=exit_date,
                amount=-float(exit_valuation.cg_tax_inr),
                category="capital_gains_tax",
                description="Estimated capital gains tax impact at exit",
            )
        )

    return ledger

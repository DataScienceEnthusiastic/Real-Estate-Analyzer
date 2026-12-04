from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.assumptions import AssumptionRegistry
from src.audit.trace import TraceCollector
from src.engine._shared import get_registry


@dataclass(frozen=True)
class DisbursementTranche:
    """Single construction-linked loan disbursement milestone."""

    month: int
    percentage: float
    label: str


def _validate_tranches(tranches: list[DisbursementTranche]) -> None:
    if not tranches:
        raise ValueError("Disbursement tranches list cannot be empty when calculating tranche-based Pre-EMI.")
    total_pct = sum(float(t.percentage) for t in tranches)
    if abs(total_pct - 1.0) > 1e-6:
        raise ValueError(f"Disbursement tranche percentages must sum to 1.0, got {total_pct:.6f}.")
    for tranche in tranches:
        if tranche.month < 0 or tranche.percentage < 0.0:
            raise ValueError(f"Invalid disbursement tranche: {tranche}")


def load_disbursement_schedule_from_assumptions(
    assumptions: Optional[AssumptionRegistry] = None,
) -> list[DisbursementTranche]:
    """Loads the configured construction disbursement schedule from the assumption registry."""
    reg = get_registry(assumptions)
    raw = reg.get_value("default_construction_disbursement_schedule")
    if not isinstance(raw, list):
        raise ValueError("Assumption 'default_construction_disbursement_schedule' must be a list of tranche mappings.")
    tranches = [
        DisbursementTranche(
            month=int(item["month"]),
            percentage=float(item["percentage"]),
            label=str(item.get("label", f"tranche_{idx}")),
        )
        for idx, item in enumerate(raw)
    ]
    _validate_tranches(tranches)
    return tranches


def calculate_monthly_pre_emi_schedule(
    loan_amount: float,
    annual_interest_rate: float,
    possession_months: int,
    tranches: Optional[list[DisbursementTranche]] = None,
    assumptions: Optional[AssumptionRegistry] = None,
) -> list[float]:
    """Computes month-by-month Pre-EMI interest on cumulatively drawn loan balance."""
    if possession_months <= 0 or loan_amount <= 0.0 or annual_interest_rate <= 0.0:
        return [0.0] * max(0, possession_months)

    reg = get_registry(assumptions)
    resolved_tranches = tranches if tranches is not None else load_disbursement_schedule_from_assumptions(reg)
    _validate_tranches(resolved_tranches)

    monthly_rate = annual_interest_rate / 12.0
    monthly_interest: list[float] = []
    for month_idx in range(1, possession_months + 1):
        # Month m reflects tranches released at or before month m-1 (e.g., month 0 at booking, month 6 at m=7)
        drawn_fraction = min(1.0, sum(t.percentage for t in resolved_tranches if t.month <= (month_idx - 1)))
        monthly_interest.append(loan_amount * drawn_fraction * monthly_rate)
    return monthly_interest


def calculate_pre_emi_interest(
    loan_amount: float,
    annual_interest_rate: float,
    possession_months: int,
    tranches: Optional[list[DisbursementTranche]] = None,
    assumptions: Optional[AssumptionRegistry] = None,
    trace: Optional[TraceCollector] = None,
) -> float:
    """Calculates total Pre-EMI interest accrued across construction months on drawn balance."""
    reg = get_registry(assumptions)
    used_default_schedule = tranches is None
    resolved_tranches = tranches if tranches is not None else load_disbursement_schedule_from_assumptions(reg)
    monthly_series = calculate_monthly_pre_emi_schedule(
        loan_amount=loan_amount,
        annual_interest_rate=annual_interest_rate,
        possession_months=possession_months,
        tranches=resolved_tranches,
        assumptions=reg,
    )
    total_pre_emi = float(sum(monthly_series))

    if trace is not None:
        warnings: list[str] = []
        used_keys: list[str] = []
        if used_default_schedule:
            sched_assumption = reg.get("default_construction_disbursement_schedule")
            used_keys.append(sched_assumption.key)
            if sched_assumption.confidence == "low":
                warnings.append(
                    "Default construction disbursement schedule is a low-confidence placeholder; replace with builder/bank schedule."
                )
        trace.add(
            output_name="total_pre_emi_interest_inr",
            formula="sum_{m=1..possession_months}(loan_amount * cumulative_drawn_pct(m) * (annual_rate / 12))",
            inputs={
                "loan_amount": loan_amount,
                "annual_interest_rate": annual_interest_rate,
                "possession_months": possession_months,
                "tranche_count": len(resolved_tranches),
            },
            result=total_pre_emi,
            assumptions=used_keys,
            warnings=warnings,
        )
    return total_pre_emi

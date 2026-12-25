"""Backward-compatible wrapper preserving imports from src.finance_engine."""

from src.engine.acquisition import compute_acquisition_costs
from src.engine.batch_runner import run_monte_carlo_batch
from src.engine.benchmarks import compute_liquid_benchmarks
from src.engine.debt import (
    build_amortization_schedule,
    calculate_monthly_emi,
    compute_loan_breakdown,
    compute_rbi_max_ltv,
)
from src.engine.exit import compute_exit_valuation
from src.engine.pre_emi import (
    DisbursementTranche,
    calculate_monthly_pre_emi_schedule,
    calculate_pre_emi_interest,
    load_disbursement_schedule_from_assumptions,
)
from src.engine.operations import (
    _cumulative_appreciation_factor,
    compute_operating_cash_flows,
    estimate_annual_property_tax,
    estimate_monthly_maintenance,
)
from src.engine.cashflow_ledger import (
    CashFlowEvent,
    CashFlowLedger,
    build_underwriting_cashflow_ledger,
)
from src.engine.returns import calculate_equity_irr, calculate_npv, calculate_xirr
from src.engine.tax import _investor_tax_multiplier, compute_tax_multiplier
from src.engine.underwriting import (
    buy_vs_rent,
    run_full_underwriting_matrix,
    run_scenario_underwriting,
)

__all__ = [
    "CashFlowEvent",
    "CashFlowLedger",
    "DisbursementTranche",
    "_cumulative_appreciation_factor",
    "_investor_tax_multiplier",
    "build_amortization_schedule",
    "build_underwriting_cashflow_ledger",
    "buy_vs_rent",
    "calculate_equity_irr",
    "calculate_monthly_emi",
    "calculate_monthly_pre_emi_schedule",
    "calculate_npv",
    "calculate_pre_emi_interest",
    "calculate_xirr",
    "compute_acquisition_costs",
    "compute_exit_valuation",
    "compute_liquid_benchmarks",
    "run_monte_carlo_batch",
    "compute_loan_breakdown",
    "compute_operating_cash_flows",
    "compute_rbi_max_ltv",
    "compute_tax_multiplier",
    "estimate_annual_property_tax",
    "estimate_monthly_maintenance",
    "load_disbursement_schedule_from_assumptions",
    "run_full_underwriting_matrix",
    "run_scenario_underwriting",
]

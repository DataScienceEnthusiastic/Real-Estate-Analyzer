from __future__ import annotations

from typing import Optional, Tuple

from src.assumptions import AssumptionRegistry
from src.audit.trace import TraceCollector
from src.engine._shared import get_registry
from src.engine.returns import calculate_equity_irr
from src.engine.tax import compute_tax_multiplier
from src.models import (
    AlternativeBenchmarkResult,
    CashFlowYear,
    FinancingInput,
    InvestorProfile,
)


def compute_liquid_benchmarks(
    required_upfront_cash: float,
    annual_cash_flows: list[CashFlowYear],
    re_terminal_net_equity: float,
    re_irr_pct: Optional[float],
    investor: InvestorProfile,
    financing_input: FinancingInput,
    macro: Optional[dict[str, float]] = None,
    assumptions: Optional[AssumptionRegistry] = None,
    trace: Optional[TraceCollector] = None,
) -> Tuple[AlternativeBenchmarkResult, AlternativeBenchmarkResult]:
    """
    Simulates SBI Term Deposit and Nifty 50 TRI under strict annual cash-flow parity.
    Every annual deficit in real estate is funded by the benchmark investor as an extra deposit.
    """
    reg = get_registry(assumptions)
    tax_mult = compute_tax_multiplier(investor, assumptions=reg)

    fd_gross = float(reg.get_value("liquid_benchmark_fd_rate_pct"))
    fd_post_tax = fd_gross * max(0.0, 1.0 - investor.marginal_tax_slab_pct * tax_mult)

    nifty_cagr = financing_input.nifty_benchmark_cagr_pct
    eq_exemption = float(reg.get_value("equity_ltcg_annual_exemption_inr"))
    eq_ltcg_rate = float(reg.get_value("equity_ltcg_rate_pct"))
    eq_stcg_rate = float(reg.get_value("equity_stcg_rate_pct"))

    fd_wealth = required_upfront_cash
    nifty_wealth = required_upfront_cash
    nifty_principal_invested = required_upfront_cash

    fd_trajectory: list[float] = [fd_wealth]
    nifty_trajectory: list[float] = [nifty_wealth]

    for idx, cf in enumerate(annual_cash_flows, start=1):
        parity_diff = -cf.net_cash_flow

        fd_wealth = max(0.0, fd_wealth * (1.0 + fd_post_tax) + parity_diff)
        fd_trajectory.append(fd_wealth)

        nifty_pre_wd = nifty_wealth * (1.0 + nifty_cagr)
        if parity_diff >= 0.0:
            nifty_wealth = max(0.0, nifty_pre_wd + parity_diff)
            nifty_principal_invested += parity_diff
        else:
            withdrawal = min(nifty_pre_wd, -parity_diff)
            if nifty_pre_wd > 0.0:
                cost_fraction = min(1.0, nifty_principal_invested / nifty_pre_wd)
                principal_withdrawn = withdrawal * cost_fraction
                realized_gain = max(0.0, withdrawal - principal_withdrawn)
                nifty_principal_invested = max(0.0, nifty_principal_invested - principal_withdrawn)
                if idx > 1:
                    wd_tax = max(0.0, realized_gain - eq_exemption) * eq_ltcg_rate * tax_mult
                else:
                    wd_tax = realized_gain * eq_stcg_rate * tax_mult
                nifty_wealth = max(0.0, nifty_pre_wd - withdrawal - wd_tax)
            else:
                nifty_wealth = 0.0
        nifty_trajectory.append(nifty_wealth)

    nifty_capital_gain = max(0.0, nifty_wealth - nifty_principal_invested)
    taxable_nifty_gain = max(0.0, nifty_capital_gain - eq_exemption)
    nifty_exit_tax = taxable_nifty_gain * eq_ltcg_rate * tax_mult
    nifty_terminal_post_tax = max(0.0, nifty_wealth - nifty_exit_tax)

    if trace is not None:
        trace.add(
            output_name="fd_benchmark_wealth_inr",
            formula="Year-by-year compounding of upfront + cash-flow parity at post-tax FD rate",
            inputs={"required_upfront_cash": required_upfront_cash, "fd_post_tax_rate": fd_post_tax},
            result=fd_wealth,
            assumptions=["liquid_benchmark_fd_rate_pct", "health_education_cess_pct"],
        )
        trace.add(
            output_name="nifty_benchmark_wealth_inr",
            formula="Year-by-year compounding of upfront + cash-flow parity at Nifty CAGR minus exit LTCG",
            inputs={"required_upfront_cash": required_upfront_cash, "nifty_cagr": nifty_cagr},
            result=nifty_terminal_post_tax,
            assumptions=["equity_ltcg_annual_exemption_inr", "equity_ltcg_rate_pct", "equity_stcg_rate_pct"],
        )

    nifty_cfs = [-required_upfront_cash] + [cf.net_cash_flow for cf in annual_cash_flows]
    nifty_cfs[-1] += nifty_terminal_post_tax
    nifty_post_tax_irr = calculate_equity_irr(nifty_cfs)

    fd_advantage = re_terminal_net_equity - fd_wealth
    nifty_advantage = re_terminal_net_equity - nifty_terminal_post_tax

    fd_irr_spread = (re_irr_pct - (fd_post_tax * 100.0)) if re_irr_pct is not None else 0.0
    nifty_irr_spread = (re_irr_pct - nifty_post_tax_irr) if (re_irr_pct is not None and nifty_post_tax_irr is not None) else 0.0

    fd_result = AlternativeBenchmarkResult(
        benchmark_name="SBI Fixed Deposit (Post-Tax)",
        annual_return_pct=fd_post_tax * 100.0,
        terminal_wealth_post_tax=fd_wealth,
        net_wealth_advantage_inr=fd_advantage,
        irr_spread_pct=fd_irr_spread,
        trajectory=fd_trajectory,
        gross_wealth=fd_wealth,
        principal_invested=required_upfront_cash + sum(max(0.0, -cf.net_cash_flow) for cf in annual_cash_flows),
        exit_tax=0.0,
        pre_tax_cagr_pct=fd_gross * 100.0,
        post_tax_irr_pct=fd_post_tax * 100.0,
    )

    nifty_result = AlternativeBenchmarkResult(
        benchmark_name="Nifty 50 TRI (Post-Tax)",
        annual_return_pct=nifty_post_tax_irr if nifty_post_tax_irr is not None else (nifty_cagr * 100.0),
        terminal_wealth_post_tax=nifty_terminal_post_tax,
        net_wealth_advantage_inr=nifty_advantage,
        irr_spread_pct=nifty_irr_spread,
        trajectory=nifty_trajectory,
        gross_wealth=nifty_wealth,
        principal_invested=nifty_principal_invested,
        exit_tax=nifty_exit_tax,
        pre_tax_cagr_pct=nifty_cagr * 100.0,
        post_tax_irr_pct=nifty_post_tax_irr,
    )

    return fd_result, nifty_result

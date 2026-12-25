from __future__ import annotations

from typing import Optional
import numpy as np

from src.assumptions import AssumptionRegistry
from src.engine._shared import get_registry
from src.engine.pre_emi import load_disbursement_schedule_from_assumptions
from src.models import (
    BatchUnderwritingResult,
    FinancingInput,
    InvestorProfile,
    PropertyInput,
)


def _as_1d_float(arr: np.ndarray, name: str, expected_len: int) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 1 or out.shape[0] != expected_len:
        raise ValueError(f"Expected 1D array of length {expected_len} for '{name}', got shape {out.shape}.")
    return out


def _vectorized_irr_pct(cf_matrix: np.ndarray) -> np.ndarray:
    """
    Computes discrete annual Equity IRR (%) row-wise via vectorized bisection on NPV(r) = 0.
    Mirrors bracket logic of calculate_equity_irr while solving thousands of paths simultaneously.
    """
    n_paths, n_cols = cf_matrix.shape
    irr_pct = np.full(n_paths, np.nan, dtype=np.float64)
    if n_paths == 0 or n_cols < 2:
        return irr_pct

    has_neg = np.any(cf_matrix < 0.0, axis=1)
    has_pos = np.any(cf_matrix > 0.0, axis=1)
    valid_sign = has_neg & has_pos
    if not np.any(valid_sign):
        return irr_pct

    exponents = np.arange(n_cols, dtype=np.float64)[None, :]  # shape (1, T)

    def eval_npv(rates: np.ndarray, rows: np.ndarray) -> np.ndarray:
        # rates shape (M,), rows shape (M, T)
        bases = np.maximum(1e-9, 1.0 + rates)[:, None]
        discounts = np.power(bases, exponents)
        return np.sum(rows / discounts, axis=1)

    low_bracket = np.full(n_paths, -0.95, dtype=np.float64)
    high_bracket = np.full(n_paths, 10.0, dtype=np.float64)

    f_low_wide = np.zeros(n_paths, dtype=np.float64)
    f_high_wide = np.zeros(n_paths, dtype=np.float64)
    f_low_wide[valid_sign] = eval_npv(low_bracket[valid_sign], cf_matrix[valid_sign])
    f_high_wide[valid_sign] = eval_npv(high_bracket[valid_sign], cf_matrix[valid_sign])

    wide_ok = valid_sign & (f_low_wide * f_high_wide <= 0.0)
    need_narrow = valid_sign & ~wide_ok
    narrow_ok = np.zeros(n_paths, dtype=bool)
    if np.any(need_narrow):
        n_low = np.full(np.sum(need_narrow), -0.50, dtype=np.float64)
        n_high = np.full(np.sum(need_narrow), 2.0, dtype=np.float64)
        fn_low = eval_npv(n_low, cf_matrix[need_narrow])
        fn_high = eval_npv(n_high, cf_matrix[need_narrow])
        sub_ok = fn_low * fn_high <= 0.0
        narrow_indices = np.where(need_narrow)[0][sub_ok]
        narrow_ok[narrow_indices] = True
        low_bracket[narrow_indices] = -0.50
        high_bracket[narrow_indices] = 2.0
        f_low_wide[narrow_indices] = fn_low[sub_ok]

    solve_mask = wide_ok | narrow_ok
    if not np.any(solve_mask):
        return irr_pct

    rows_sub = cf_matrix[solve_mask]
    lo = low_bracket[solve_mask].copy()
    hi = high_bracket[solve_mask].copy()
    f_lo = f_low_wide[solve_mask].copy()

    # 60 bisection steps achieve < 1e-17 root tolerance with guaranteed convergence
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        f_mid = eval_npv(mid, rows_sub)
        go_right = (f_lo * f_mid) > 0.0
        lo = np.where(go_right, mid, lo)
        f_lo = np.where(go_right, f_mid, f_lo)
        hi = np.where(go_right, hi, mid)

    irr_pct[solve_mask] = 0.5 * (lo + hi) * 100.0
    return irr_pct


def run_monte_carlo_batch(
    property_input: PropertyInput,
    financing_input: FinancingInput,
    investor: InvestorProfile,
    appreciation_rates: np.ndarray,
    vacancy_months: np.ndarray,
    loan_rates: np.ndarray,
    exit_discounts: np.ndarray,
    uc_delay_months: np.ndarray,
    rent_escalation_rates: Optional[np.ndarray] = None,
    entry_price_multipliers: Optional[np.ndarray] = None,
    rent_multipliers: Optional[np.ndarray] = None,
    assumptions: Optional[AssumptionRegistry] = None,
) -> BatchUnderwritingResult:
    """
    NumPy-vectorized multi-path underwriting simulator replicating scalar acquisition,
    debt/Pre-EMI amortization, operations, Indian tax regimes, exit valuation, and
    liquid benchmarks (SBI FD + Nifty 50 TRI) across N scenario paths simultaneously.
    """
    reg = get_registry(assumptions)
    appr_arr = np.asarray(appreciation_rates, dtype=np.float64)
    if appr_arr.ndim != 1:
        raise ValueError(f"Expected 1D array for 'appreciation_rates', got shape {appr_arr.shape}.")
    n_paths = appr_arr.shape[0]

    vac_arr = _as_1d_float(vacancy_months, "vacancy_months", n_paths)
    rate_arr = _as_1d_float(loan_rates, "loan_rates", n_paths)
    disc_arr = _as_1d_float(exit_discounts, "exit_discounts", n_paths)
    uc_delay_arr = np.rint(_as_1d_float(uc_delay_months, "uc_delay_months", n_paths)).astype(np.int64)

    if rent_escalation_rates is None:
        rent_esc_arr = np.full(n_paths, float(financing_input.annual_rent_escalation_pct), dtype=np.float64)
    else:
        rent_esc_arr = _as_1d_float(rent_escalation_rates, "rent_escalation_rates", n_paths)

    if entry_price_multipliers is None:
        entry_mult_arr = np.ones(n_paths, dtype=np.float64)
    else:
        entry_mult_arr = _as_1d_float(entry_price_multipliers, "entry_price_multipliers", n_paths)

    if rent_multipliers is None:
        rent_mult_arr = np.ones(n_paths, dtype=np.float64)
    else:
        rent_mult_arr = _as_1d_float(rent_multipliers, "rent_multipliers", n_paths)

    if n_paths == 0:
        empty = np.empty(0, dtype=np.float64)
        return BatchUnderwritingResult(
            n_paths=0,
            equity_irr_pct=empty,
            npv_inr=empty,
            terminal_net_equity_inr=empty,
            fd_terminal_wealth_inr=empty,
            nifty_terminal_wealth_inr=empty,
            min_cash_buffer_inr=empty,
            yr3_capital_recovery_ratio=empty,
            all_in_acquisition_cost_inr=empty,
            required_upfront_cash_inr=empty,
        )

    # ------------------------------------------------------------------
    # 1. Acquisition Costs (Vectorized across N)
    # ------------------------------------------------------------------
    asset_class = getattr(property_input, "asset_class", "residential_flat")
    agreement_val = float(property_input.agreement_value_inr) * entry_mult_arr
    carpet_sqft = float(property_input.carpet_area_sqft)
    rr_market_val = carpet_sqft * float(property_input.rr_rate_primary_sqft)
    stamp_duty_base = np.maximum(agreement_val, rr_market_val)

    urban_jurisdictions = {"PMC", "PCMC", "Cantonment"}
    sd_rate_key = "stamp_duty_urban_male_pct" if property_input.jurisdiction in urban_jurisdictions else "stamp_duty_rural_male_pct"
    base_sd_rate = float(reg.get_value(sd_rate_key))
    female_rebate = float(reg.get_value("stamp_duty_female_rebate_pct"))
    rebate = 0.0
    if asset_class in {"residential_flat", "independent_house"}:
        if property_input.buyer_ownership in {"sole_female", "female_joint"}:
            rebate = female_rebate
        elif property_input.buyer_ownership == "male_female_50_50":
            rebate = female_rebate * 0.5
    effective_sd_rate = max(0.0, base_sd_rate - rebate)
    stamp_duty_inr = stamp_duty_base * effective_sd_rate

    reg_fee_pct = float(reg.get_value("registration_fee_pct"))
    reg_fee_cap = float(reg.get_value("registration_fee_cap_inr"))
    registration_fee_inr = np.minimum(stamp_duty_base * reg_fee_pct, reg_fee_cap)

    gst_inr = np.zeros(n_paths, dtype=np.float64)
    if property_input.property_status == "under_construction":
        if asset_class == "na_plot":
            gst_inr = np.zeros(n_paths, dtype=np.float64)
        elif asset_class == "commercial_shop":
            gst_inr = agreement_val * float(reg.get_value("gst_uc_commercial_pct"))
        else:
            aff_price_cap = float(reg.get_value("gst_uc_affordable_price_cap_inr"))
            aff_carpet_cap = float(reg.get_value("gst_uc_affordable_carpet_cap_sqft"))
            aff_gst = float(reg.get_value("gst_uc_affordable_pct"))
            non_aff_gst = float(reg.get_value("gst_uc_non_affordable_pct"))
            is_aff = (agreement_val <= aff_price_cap) & (carpet_sqft <= aff_carpet_cap)
            gst_inr = agreement_val * np.where(is_aff, aff_gst, non_aff_gst)

    brok_pct = float(reg.get_value("standard_resale_brokerage_pct"))
    brok_gst = float(reg.get_value("brokerage_gst_rate_pct"))
    buy_brokerage_inr = (
        agreement_val * brok_pct * (1.0 + brok_gst)
        if property_input.brokerage_enabled
        else np.zeros(n_paths, dtype=np.float64)
    )
    interiors = float(financing_input.interiors_and_misc_inr)
    all_in_cost = agreement_val + stamp_duty_inr + registration_fee_inr + gst_inr + buy_brokerage_inr + interiors

    # ------------------------------------------------------------------
    # 2. Regulatory LTV, Loan Amount & Month-by-Month Debt Simulation
    # ------------------------------------------------------------------
    if asset_class == "commercial_shop":
        rbi_max_ltv = np.full(n_paths, float(reg.get_value("commercial_max_ltv_pct")), dtype=np.float64)
    elif asset_class == "na_plot":
        rbi_max_ltv = np.full(n_paths, float(reg.get_value("plot_max_ltv_pct")), dtype=np.float64)
    else:
        tier1_cap = float(reg.get_value("rbi_ltv_tier1_cap_inr"))
        tier2_cap = float(reg.get_value("rbi_ltv_tier2_cap_inr"))
        ltv1 = float(reg.get_value("max_ltv_upto_30l_pct"))
        ltv2 = float(reg.get_value("max_ltv_30l_to_75l_pct"))
        ltv3 = float(reg.get_value("max_ltv_above_75l_pct"))
        rbi_max_ltv = np.where(agreement_val <= tier1_cap, ltv1, np.where(agreement_val <= tier2_cap, ltv2, ltv3))

    effective_ltv = np.minimum(float(financing_input.desired_ltv_pct), rbi_max_ltv)
    loan_amount = agreement_val * effective_ltv
    loan_orig_motd = loan_amount * max(0.0, float(financing_input.loan_origination_and_motd_pct))
    required_upfront_cash = all_in_cost - loan_amount + loan_orig_motd

    h = int(financing_input.holding_period_years)
    sim_years = max(h, 3)
    tenure_years = int(financing_input.loan_tenure_years)
    n_emi_months = max(1, tenure_years * 12)
    monthly_rate = rate_arr / 12.0

    # Regular monthly EMI handling 0% interest edge case safely
    pos_rate = (loan_amount > 0.0) & (rate_arr > 0.0)
    zero_rate = (loan_amount > 0.0) & (rate_arr == 0.0)
    regular_emi = np.zeros(n_paths, dtype=np.float64)
    if np.any(pos_rate):
        r_pos = monthly_rate[pos_rate]
        fac = np.power(1.0 + r_pos, n_emi_months)
        regular_emi[pos_rate] = loan_amount[pos_rate] * (r_pos * fac) / (fac - 1.0)
    if np.any(zero_rate):
        regular_emi[zero_rate] = loan_amount[zero_rate] / float(n_emi_months)

    is_uc = property_input.property_status == "under_construction"
    if is_uc:
        uc_months_arr = np.maximum(0, int(property_input.expected_possession_months) + uc_delay_arr)
        tranches = load_disbursement_schedule_from_assumptions(reg)
        max_sim_months = sim_years * 12
        drawn_fractions = np.array(
            [min(1.0, sum(tr.percentage for tr in tranches if tr.month <= (m - 1))) for m in range(1, max_sim_months + 1)],
            dtype=np.float64,
        )
    else:
        uc_months_arr = np.zeros(n_paths, dtype=np.int64)
        drawn_fractions = np.zeros(sim_years * 12, dtype=np.float64)

    annual_prepayment = max(0.0, float(getattr(financing_input, "annual_prepayment_inr", 0.0)))
    current_balance = loan_amount.copy()
    post_possession_month = np.zeros(n_paths, dtype=np.int64)

    annual_emi_mat = np.zeros((n_paths, sim_years), dtype=np.float64)
    annual_interest_mat = np.zeros((n_paths, sim_years), dtype=np.float64)
    closing_balance_mat = np.zeros((n_paths, sim_years), dtype=np.float64)

    for yr_idx in range(sim_years):
        yr_emi = np.zeros(n_paths, dtype=np.float64)
        yr_int = np.zeros(n_paths, dtype=np.float64)
        for m_in_yr in range(12):
            m_global = yr_idx * 12 + (m_in_yr + 1)
            in_pre_emi = is_uc & (m_global <= uc_months_arr) & (loan_amount > 0.0)
            in_amort = ~in_pre_emi & (current_balance > 0.0)

            interest_m = np.zeros(n_paths, dtype=np.float64)
            principal_m = np.zeros(n_paths, dtype=np.float64)
            emi_m = np.zeros(n_paths, dtype=np.float64)

            if is_uc and np.any(in_pre_emi):
                pre_int = loan_amount * drawn_fractions[m_global - 1] * monthly_rate
                interest_m = np.where(in_pre_emi, pre_int, interest_m)
                emi_m = np.where(in_pre_emi, pre_int, emi_m)

            if np.any(in_amort):
                post_possession_month = np.where(~in_pre_emi, post_possession_month + 1, post_possession_month)
                amort_int = np.where(in_amort, current_balance * monthly_rate, 0.0)
                is_final_m = in_amort & ((current_balance + amort_int) <= regular_emi)
                is_normal_m = in_amort & ~is_final_m

                prin_normal = np.where(is_normal_m, regular_emi - amort_int, 0.0)
                prin_final = np.where(is_final_m, current_balance, 0.0)

                interest_m = np.where(in_amort, amort_int, interest_m)
                principal_m = prin_normal + prin_final
                emi_m = np.where(is_final_m, prin_final + amort_int, np.where(is_normal_m, regular_emi, emi_m))
                current_balance = np.where(in_amort, np.maximum(0.0, current_balance - principal_m), current_balance)

                if annual_prepayment > 0.0:
                    can_prepay = in_amort & (post_possession_month % 12 == 0) & (current_balance > 0.0)
                    extra_pre = np.where(can_prepay, np.minimum(current_balance, annual_prepayment), 0.0)
                    emi_m = emi_m + extra_pre
                    current_balance = np.maximum(0.0, current_balance - extra_pre)
            else:
                # Track post-possession count cleanly even after loan payoff
                post_possession_month = np.where(~in_pre_emi, post_possession_month + 1, post_possession_month)

            yr_emi += emi_m
            yr_int += interest_m

        annual_emi_mat[:, yr_idx] = yr_emi
        annual_interest_mat[:, yr_idx] = yr_int
        closing_balance_mat[:, yr_idx] = current_balance

    # ------------------------------------------------------------------
    # 3. Operating Cash Flows, Tax Regimes & Appreciation Trajectory
    # ------------------------------------------------------------------
    cess = float(reg.get_value("health_education_cess_pct"))
    tax_mult = (1.0 + max(0.0, float(investor.surcharge_rate_pct))) * (1.0 + cess)
    pre_const_amort_years = int(reg.get_value("pre_construction_interest_amort_years"))
    rental_std_ded = float(reg.get_value("rental_std_deduction_pct"))
    so_int_cap = float(reg.get_value("interest_deduction_cap_self_occupied_inr"))
    hp_cf_years = int(reg.get_value("hp_loss_carryforward_years"))
    ltcg_rate = float(reg.get_value("ltcg_tax_rate_post_july2024_pct"))
    ltcg_years = float(reg.get_value("ltcg_holding_threshold_years"))
    resolved_anchor = float(financing_input.long_term_appreciation_anchor_pct)
    reversion_weight = float(reg.get_value("appreciation_mean_reversion_weight"))

    land_share = float(getattr(property_input, "land_value_share_pct", 0.0))
    struct_depr = float(getattr(property_input, "structure_depreciation_pct", 0.0))
    split_house_depr = (asset_class == "independent_house") and (0.0 < land_share <= 1.0) and (struct_depr > 0.0)

    tax_cost_basis = agreement_val + stamp_duty_inr + registration_fee_inr + gst_inr
    base_rent = np.zeros(n_paths, dtype=np.float64) if asset_class == "na_plot" else float(property_input.monthly_rent_inr) * rent_mult_arr
    base_maint = float(financing_input.monthly_society_maintenance_inr)
    base_ptax = float(financing_input.annual_property_tax_inr)
    capex_reserve_pct = max(0.0, float(financing_input.capex_and_turnover_reserve_pct))
    sell_brok_mult = brok_pct * (1.0 + brok_gst) if property_input.sell_brokerage_enabled else 0.0

    pre_const_pool = np.zeros(n_paths, dtype=np.float64)
    pre_emi_annual_inst = np.zeros(n_paths, dtype=np.float64)
    pre_emi_years_left = np.zeros(n_paths, dtype=np.int64)
    loss_pool = np.zeros((n_paths, sim_years + hp_cf_years + 2), dtype=np.float64)

    net_cf_mat = np.zeros((n_paths, sim_years), dtype=np.float64)
    liquid_buf = float(investor.total_liquid_savings_inr) - required_upfront_cash
    min_cash_buffer = liquid_buf.copy()

    cum_appr_factor = np.ones(n_paths, dtype=np.float64)
    terminal_net_exit_H = np.zeros(n_paths, dtype=np.float64)
    yr3_net_exit_equity = np.zeros(n_paths, dtype=np.float64)

    for t in range(1, sim_years + 1):
        m_start = (t - 1) * 12
        if is_uc:
            uc_in_year = np.clip(uc_months_arr - m_start, 0, 12)
        else:
            uc_in_year = np.zeros(n_paths, dtype=np.int64)
        active_rent_months = np.maximum(0, 12 - uc_in_year).astype(np.float64)

        rent_mult_t = np.power(1.0 + rent_esc_arr, t - 1)
        opex_mult_t = (1.0 + float(financing_input.cpi_inflation_pct)) ** (t - 1)

        gross_rent_t = (base_rent * active_rent_months) * rent_mult_t
        annual_ptax_t = base_ptax * opex_mult_t
        monthly_maint_t = base_maint * opex_mult_t

        annual_emi_t = annual_emi_mat[:, t - 1]
        annual_int_t = annual_interest_mat[:, t - 1]
        closing_bal_t = closing_balance_mat[:, t - 1]

        # Pre-construction Section 24(b) pooling vs 5-year post-possession amortization
        still_uc_full_year = is_uc & (active_rent_months == 0.0)
        pre_const_pool = np.where(still_uc_full_year, pre_const_pool + annual_int_t, pre_const_pool)

        start_amort = (~still_uc_full_year) & (pre_const_pool > 0.0) & (pre_emi_years_left == 0)
        pre_emi_annual_inst = np.where(start_amort, pre_const_pool / float(pre_const_amort_years), pre_emi_annual_inst)
        pre_const_pool = np.where(start_amort, 0.0, pre_const_pool)
        pre_emi_years_left = np.where(start_amort, pre_const_amort_years, pre_emi_years_left)

        take_amort = (~still_uc_full_year) & (pre_emi_years_left > 0)
        pre_emi_amort_t = np.where(take_amort, pre_emi_annual_inst, 0.0)
        pre_emi_years_left = np.where(take_amort, pre_emi_years_left - 1, pre_emi_years_left)
        deductible_int_t = np.where(still_uc_full_year, 0.0, annual_int_t + pre_emi_amort_t)

        if property_input.use_case == "investment_rental":
            vacancy_loss_t = np.where(active_rent_months > 0.0, gross_rent_t * (vac_arr / 12.0), 0.0)
            egi_t = np.maximum(0.0, gross_rent_t - vacancy_loss_t)
        else:
            vacancy_loss_t = np.zeros(n_paths, dtype=np.float64)
            egi_t = gross_rent_t

        capex_t = np.where(active_rent_months > 0.0, egi_t * capex_reserve_pct, 0.0)
        opex_t = (monthly_maint_t * active_rent_months) + annual_ptax_t + capex_t
        noi_t = egi_t - opex_t

        # House property estimated tax effect (NA plots claim zero HP deduction/shield)
        if asset_class == "na_plot":
            tax_impact_t = np.zeros(n_paths, dtype=np.float64)
        elif property_input.use_case == "investment_rental":
            nav_t = np.where(active_rent_months > 0.0, np.maximum(0.0, egi_t - annual_ptax_t), 0.0)
            std_ded_t = nav_t * rental_std_ded
            net_hp_t = np.where(active_rent_months > 0.0, nav_t - std_ded_t - deductible_int_t, 0.0)

            if investor.tax_regime == "new":
                tax_impact_t = np.maximum(0.0, net_hp_t) * float(investor.marginal_tax_slab_pct) * tax_mult
            else:
                tax_impact_t = np.zeros(n_paths, dtype=np.float64)
                pos_mask = net_hp_t > 0.0
                if np.any(pos_mask):
                    rem_profit = np.where(pos_mask, net_hp_t, 0.0)
                    start_exp = max(1, t)
                    for exp_yr in range(start_exp, t + hp_cf_years + 1):
                        absorbed = np.minimum(rem_profit, loss_pool[:, exp_yr])
                        loss_pool[:, exp_yr] -= absorbed
                        rem_profit -= absorbed
                    tax_impact_t = np.where(pos_mask, rem_profit * float(investor.marginal_tax_slab_pct) * tax_mult, tax_impact_t)

                non_pos_mask = ~pos_mask
                if np.any(non_pos_mask):
                    taxable_adj = np.maximum(-so_int_cap, net_hp_t)
                    unabsorbed = np.maximum(0.0, -(net_hp_t - taxable_adj))
                    loss_pool[:, t + hp_cf_years] = np.where(non_pos_mask, loss_pool[:, t + hp_cf_years] + unabsorbed, loss_pool[:, t + hp_cf_years])
                    tax_impact_t = np.where(non_pos_mask, taxable_adj * float(investor.marginal_tax_slab_pct) * tax_mult, tax_impact_t)
        else:
            if investor.tax_regime == "old":
                self_use_sav = np.where(
                    active_rent_months > 0.0,
                    np.minimum(deductible_int_t, so_int_cap) * float(investor.marginal_tax_slab_pct) * tax_mult,
                    0.0,
                )
            else:
                self_use_sav = np.zeros(n_paths, dtype=np.float64)
            tax_impact_t = -self_use_sav

        if property_input.use_case == "investment_rental":
            net_cf_t = noi_t - annual_emi_t - tax_impact_t
        else:
            net_outflow_buy_t = annual_emi_t + opex_t + tax_impact_t
            net_cf_t = gross_rent_t - net_outflow_buy_t

        net_cf_mat[:, t - 1] = net_cf_t
        if t <= h:
            liquid_buf = liquid_buf + net_cf_t
            min_cash_buffer = np.minimum(min_cash_buffer, liquid_buf)

        # Appreciation rate in year t (with optional Year-6+ mean reversion)
        if financing_input.mean_revert_appreciation_after_yr5 and t > 5:
            w_t = min(1.0, (t - 5) / 5.0) * reversion_weight
            rate_t = (1.0 - w_t) * appr_arr + w_t * resolved_anchor
        else:
            rate_t = appr_arr
        cum_appr_factor = cum_appr_factor * (1.0 + rate_t)

        if split_house_depr:
            prop_val_t = agreement_val * land_share * cum_appr_factor + agreement_val * (1.0 - land_share) * ((1.0 - struct_depr) ** t)
        else:
            prop_val_t = agreement_val * cum_appr_factor

        if t == h or t == 3:
            exit_price_t = prop_val_t * (1.0 - disc_arr)
            sell_brok_t = exit_price_t * sell_brok_mult
            cg_t = np.maximum(0.0, exit_price_t - sell_brok_t - tax_cost_basis)
            cg_rate_t = ltcg_rate if float(t) > ltcg_years else float(investor.marginal_tax_slab_pct)
            cg_tax_t = cg_t * cg_rate_t * tax_mult
            net_exit_t = exit_price_t - sell_brok_t - closing_bal_t - cg_tax_t
            if t == h:
                terminal_net_exit_H = net_exit_t
            if t == 3:
                yr3_net_exit_equity = net_exit_t

    # Year-3 capital recovery ratio under forced sale
    cash_invested_3yr = required_upfront_cash + np.sum(np.maximum(0.0, -net_cf_mat[:, :3]), axis=1)
    yr3_capital_recovery_ratio = np.where(cash_invested_3yr > 0.0, yr3_net_exit_equity / cash_invested_3yr, 0.0)

    # ------------------------------------------------------------------
    # 4. Cash-Flow Vector, IRR, NPV & Liquid Benchmarks (Hold H)
    # ------------------------------------------------------------------
    cf_hold = np.empty((n_paths, h + 1), dtype=np.float64)
    cf_hold[:, 0] = -required_upfront_cash
    cf_hold[:, 1:] = net_cf_mat[:, :h]
    cf_hold[:, -1] += terminal_net_exit_H

    equity_irr_pct = _vectorized_irr_pct(cf_hold)

    fd_gross = float(reg.get_value("liquid_benchmark_fd_rate_pct"))
    fd_post_tax = fd_gross * max(0.0, 1.0 - float(investor.marginal_tax_slab_pct) * tax_mult)
    npv_discounts = np.power(1.0 + fd_post_tax, np.arange(h + 1, dtype=np.float64))[None, :]
    npv_inr = np.sum(cf_hold / npv_discounts, axis=1)

    # Benchmark simulation under strict annual cash-flow parity
    nifty_cagr = float(financing_input.nifty_benchmark_cagr_pct)
    eq_exemption = float(reg.get_value("equity_ltcg_annual_exemption_inr"))
    eq_ltcg_rate = float(reg.get_value("equity_ltcg_rate_pct"))
    eq_stcg_rate = float(reg.get_value("equity_stcg_rate_pct"))

    fd_wealth = required_upfront_cash.copy()
    nifty_wealth = required_upfront_cash.copy()
    nifty_principal = required_upfront_cash.copy()

    for idx in range(1, h + 1):
        parity_diff = -net_cf_mat[:, idx - 1]
        fd_wealth = np.maximum(0.0, fd_wealth * (1.0 + fd_post_tax) + parity_diff)

        nifty_pre_wd = nifty_wealth * (1.0 + nifty_cagr)
        add_mask = parity_diff >= 0.0
        wd_mask = ~add_mask

        if np.any(add_mask):
            nifty_wealth = np.where(add_mask, np.maximum(0.0, nifty_pre_wd + parity_diff), nifty_wealth)
            nifty_principal = np.where(add_mask, nifty_principal + parity_diff, nifty_principal)

        if np.any(wd_mask):
            withdrawal = np.minimum(nifty_pre_wd, -parity_diff)
            has_pos_pre = wd_mask & (nifty_pre_wd > 0.0)
            cost_frac = np.where(has_pos_pre, np.minimum(1.0, nifty_principal / np.maximum(1e-9, nifty_pre_wd)), 0.0)
            prin_wd = withdrawal * cost_frac
            realized_gain = np.maximum(0.0, withdrawal - prin_wd)
            nifty_principal = np.where(has_pos_pre, np.maximum(0.0, nifty_principal - prin_wd), nifty_principal)
            if idx > 1:
                wd_tax = np.maximum(0.0, realized_gain - eq_exemption) * eq_ltcg_rate * tax_mult
            else:
                wd_tax = realized_gain * eq_stcg_rate * tax_mult
            nifty_wealth = np.where(
                wd_mask,
                np.where(has_pos_pre, np.maximum(0.0, nifty_pre_wd - withdrawal - wd_tax), 0.0),
                nifty_wealth,
            )

    nifty_cap_gain = np.maximum(0.0, nifty_wealth - nifty_principal)
    taxable_nifty_gain = np.maximum(0.0, nifty_cap_gain - eq_exemption)
    nifty_exit_tax = taxable_nifty_gain * eq_ltcg_rate * tax_mult
    nifty_terminal_post_tax = np.maximum(0.0, nifty_wealth - nifty_exit_tax)

    return BatchUnderwritingResult(
        n_paths=n_paths,
        equity_irr_pct=equity_irr_pct,
        npv_inr=npv_inr,
        terminal_net_equity_inr=terminal_net_exit_H,
        fd_terminal_wealth_inr=fd_wealth,
        nifty_terminal_wealth_inr=nifty_terminal_post_tax,
        min_cash_buffer_inr=min_cash_buffer,
        yr3_capital_recovery_ratio=yr3_capital_recovery_ratio,
        all_in_acquisition_cost_inr=all_in_cost,
        required_upfront_cash_inr=required_upfront_cash,
    )

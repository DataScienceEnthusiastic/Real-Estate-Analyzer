# Model Assumptions Reference

Every statutory rule, tax parameter, market proxy, scenario shock, and underwriting gate threshold is loaded from `data/assumptions/*.yaml` through `src/assumptions/registry.py` (`AssumptionRegistry`). Missing keys raise `MissingAssumptionError` cleanly rather than falling back to hidden constants.

## Config Files Overview

1. **`data/assumptions/statutory_maharashtra_property.yaml`** — Statutory / Regulatory
   - `stamp_duty_urban_male_pct`, `stamp_duty_rural_male_pct`, `stamp_duty_female_rebate_pct` (IGR Maharashtra / Govt of Maharashtra Finance Dept; `high` confidence)
   - `registration_fee_pct`, `registration_fee_cap_inr` (`high` confidence)
   - `gst_uc_non_affordable_pct`, `gst_uc_affordable_pct`, `gst_uc_affordable_price_cap_inr`, `gst_uc_affordable_carpet_cap_sqft`, `gst_uc_commercial_pct` (CBIC GST Council; `high` confidence)
   - `max_ltv_upto_30l_pct`, `max_ltv_30l_to_75l_pct`, `max_ltv_above_75l_pct`, `rbi_ltv_tier1_cap_inr`, `rbi_ltv_tier2_cap_inr` (RBI Circular DBR.BP.BC.No.44/08.12.015/2015-16; `high` confidence)

2. **`data/assumptions/tax_india_property.yaml`** — Tax Parameters
   - **Sourced / High:** `tds_property_threshold_inr`, `tds_property_rate_pct`, `rental_std_deduction_pct`, `ltcg_tax_rate_post_july2024_pct`, `ltcg_holding_threshold_years`, `ltcg_holding_period_months`.
   - **Migrated / Requires Verification (`low` confidence):** `tax_rule_set_financial_year`, `health_education_cess_pct`, `interest_deduction_cap_self_occupied_inr`, `hp_loss_carryforward_years`, `pre_construction_interest_amort_years`, `equity_ltcg_rate_pct`, `equity_stcg_rate_pct`, `equity_ltcg_annual_exemption_inr`.

3. **`data/assumptions/market_pune_defaults.yaml`** — Market & Placeholder Assumptions
   - **High / Medium:** `rbi_policy_repo_rate_pct` (RBI), `base_home_loan_rate_pct` (SBI card rate starting tier), `liquid_benchmark_fd_rate_pct` (SBI FD rate), `liquid_benchmark_nifty50_cagr_pct` (NSE Nifty 50 TRI trailing 10y CAGR).
   - **Low / Placeholders:** `standard_resale_brokerage_pct`, `brokerage_gst_rate_pct`, `default_monthly_maintenance_per_sqft` (`4.0`), `default_property_tax_proxy_rate` (`0.0025`), `default_pre_emi_drawdown_pct` (`0.55` legacy), `default_construction_disbursement_schedule` (`manual_placeholder` tranche table), `long_term_appreciation_anchor_pct`, `appreciation_mean_reversion_weight`.

4. **`data/assumptions/scenario_sets.yaml`** — Scenario Shocks (`pune_default_scenario_set`)
   - Migrated scenario adjustments (`upside`, `base`, `downside`). Confidence is `low` (not claimed as statistically calibrated).

5. **`data/assumptions/underwriting_profiles.yaml`** — Decision Gate Thresholds (`moderate`)
   - All Gate 1–4 thresholds migrated cleanly from baseline engine. Confidence is `low` pending institutional credit calibration.

## How Confidence Levels Work & How to Update
- **`high`**: Statutory/regulatory rule verified against primary portal or gazette text.
- **`medium`**: Published institution card rate / historical benchmark with periodic drift risk.
- **`low`**: Placeholder or repository proxy (`manual_placeholder`, `existing_repository_hardcoded_value`). Always surfaced in the UI **Warnings & Data Confidence** panel and exported reports.
- To update an assumption, edit the corresponding YAML record under `data/assumptions/`, update `source_name`, `source_url`, `confidence`, and `notes`, and run `pytest -q`.

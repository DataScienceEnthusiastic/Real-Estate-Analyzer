# Model Risk & Limitations

1. **Decision Support Only:** This application and its financial engine are strictly analytical decision-support software — **not** legal, tax, financial, or investment advice. Consult a qualified Chartered Accountant (CA), advocate, and SEBI-registered advisor before committing capital.
2. **Estimated Tax Impact (Not Exact Tax Payable):** Tax outputs in `src/engine/tax.py` are labeled **Estimated tax impact** because individual tax positions vary (employer perquisites, marginal surcharge transitions, joint-owner splitting ratios, Section 54/54EC rollover exemptions, indexation grandfathering for pre-July 2024 acquisitions, and annual Finance Act amendments).
3. **Proxy Municipal Charges & Maintenance:** Unless exact society bills and municipal PMC/PCMC property tax demand notices are entered by the user, `estimate_monthly_maintenance` and `estimate_annual_property_tax` apply low-confidence proxy assumptions (`4.0 INR/sqft/mo` and `0.0025` of taxable base).
4. **Placeholder Under-Construction Disbursement Schedule:** Without a project-specific bank/builder construction schedule, Pre-EMI uses `default_construction_disbursement_schedule` (`manual_placeholder`, `confidence: low`). Actual developer demand letters can diverge materially.
5. **Uncalibrated Scenario Shocks & Appreciation:** Future capital appreciation, rental growth, and scenario shifts (`scenario_sets.yaml`) are forward-looking assumptions. Historical trailing 10y Nifty 50 CAGR and locality price appreciation do not guarantee future returns.
6. **Liquidity & Market Data Confidence:** Default market inputs (`pune_locality_master_v3.csv`) represent locality-level portal/IGR aggregates (`Market Data Confidence: Low`), not verified comparable closing deeds. Forced exit haircuts and secondary resale timelines can differ sharply across individual societies and micro-markets.

## Pillar 2 Statistical & Calibration Risks (Phases 1 & 1.5)

7. **Pooled Mixtures Are Descriptive Only:** Pooled asset×side listing distributions exhibit locality clustering (`ICC > 0`) and quota sampling across Pune localities. Parametric bootstrap KS p-values (`bootstrap_ks_p_iid_approx_*`) and Student-t fits (bounded to `df <= 100`, `approx_normal_log_scale` when capped) are descriptive diagnostics — never definitive citywide population inference or proof of model adequacy (`optimizer-convergence-not-adequacy`).
8. **Ask-to-Close Discount Is Locality-Paired & Flats-Only:** `locality_paired_registered_to_asking_ratio` compares **locality medians** of recent verified registered deeds vs. active asking listings strictly for **residential flats** (`LOCALITY_MEDIANS_NOT_PROPERTY_PAIRED`). It does not measure property-level matched negotiation haircuts and has no registered-deed counterpart for shops, houses, or NA plots.
9. **UC Delay Hurdle & Severity Are Pincode Proxies:** `pincode_zero_median_share` and `uc_delay_hurdle_proxy` (`PINCODE_AGGREGATE_HURDLE_PROXY_NOT_PROJECT_SURVIVAL_HAZARD`) aggregate MahaRERA extended+lapsed shares and median reported delays at the **pincode** level. They must NOT be treated as individual RERA project survival hazards or censoring-adjusted delay distributions.
10. **Macro Time-Series `n_eff` & Overlapping Volatility:** NHB RESIDEX indices (`nhb_segment_id == 2`) are 4-quarter moving averages; `sigma_yoy` measures overlapping 4-quarter changes, NOT i.i.d. annual volatility. Under AR(1) persistence (`0.86–0.92`), effective sample sizes for the mean drop to **`n_eff_mean ≈ 1.1–2.0`**. Repo→SBI pass-through uses first differences only (`DW = 2.384`); levels regressions (`DW = 0.328`) are spurious. Raw `Corr(NHB Pune YoY, Repo) = 0.795` is COVID-regime confounded and prohibited from causal use.
11. **Explicit Low-Confidence Assumptions (`data/assumptions/stochastic_calibration.yaml`):** The following inputs carry `confidence: low` and MUST be swept via scenario grids rather than cited as empirical estimates:
    - Macro corridor volatility scenario multipliers `{0.75, 1.0, 1.5}x`
    - `locality_to_corridor_mapping` (boundary sensitivity for Hinjewadi, Wakad, Wagholi, Pirangut/Bhugaon, Moshi/Charholi)
    - `macro_factor_correlations` (joint correlations across appreciation, rent growth, loan rates, vacancy, exit discounts)
    - `rent_escalation_pct` (leave-and-license escalation grid)
    - `vacancy_months_scaled_beta` (zone-anchored scaled Beta draws)
    - `exit_discount_scaled_beta` (liquidity-tier scaled Beta haircuts)
    - `uc_delay_hurdle_proxy` (Beta-Binomial extended+lapsed share + Gamma severity on positive pincode medians)
    - Ecological implied yields (`IMPLIED_ECOLOGICAL_LOG_RATIO_NOT_PROPERTY_PAIRED`) and full-sample EB tables (`DO_NOT_JOIN_FULL_SAMPLE_INTO_CV` — use fold-safe `eb_shrink()` inside CV)
    - Phase 1 yield `k`-grid sensitivity (`SENSITIVITY_ONLY`)

# Forensic audit — verification and corrections (20 Dec 2026)

All five findings were checked against the actual CSVs. Verdicts and fixes below.
Pre-fix backup zip retained outside the package by the maintainer.

## Bug 1 — `is_duplicate_candidate` True for 100% of rows: CONFIRMED, FIXED
Was True for 2,926/2,926 unified rows while `duplicate_candidate_group` was populated
on only 16 rows (8 pairs; 8 secondary rows excluded from model-ready files).
Recomputed as `duplicate_candidate_group.notna()` in files 03, 04–07, 10–13.
Now: unified 16 True; flats ONLY 5; shops ONLY 0; houses ONLY 2; plots ONLY 1.

## Bug 2 — RBI HPI YoY blank in 2026: CONFIRMED, FIXED
RBI Pune HPI is one continuous FY2022-23=100 series; grouping by `nhb_segment_id`
dropped real readings. `rbi_pune_hpi_qoq_pct` / `rbi_pune_hpi_yoy_pct` now computed
continuously across all non-null RBI quarters; `rbi_pune_hpi_segment_start_100`
rebased to 100 at 2022-Q2 (first RBI quarter) and continuous.
Restored: 2026-Q1 QoQ +3.89%, YoY +10.97%; Q2 YoY +2.83%; Q3 YoY +2.14%.
NHB growth columns unchanged (still blank across NHB rebase breaks).

## Bug 3 — target-derived columns tagged as features: ALREADY FIXED + HARDENED
In the current package the named columns (price_lakh, price_crore, annual_rent_inr,
rent_per_sqft_month, log_price, log_price_per_sqft, deposit_months_of_rent,
market_to_asr_ratio, plus price_inr, price_per_sqft variants, payback, pre-leased
yield) are already tagged `TARGET_DERIVED_LEAKAGE_DO_NOT_USE_AS_FEATURE` in
`15_data_dictionary.csv` — verified, none remain FEATURE_OR_ATTRIBUTE/DERIVED.
Hardening added now:
- Reference market aggregates in files 02/08 (`*_ppsf_p25/p75`, `*_area_median_sqft`,
  `*_market_to_asr_ratio`) retagged `REFERENCE_LEAKAGE`.
- New `18_safe_feature_allowlist.csv`: explicit safe-X allowlist per model-ready
  file (124 rows) with usage tags (SAFE_X / TARGET / FILTER / SPLIT_ONLY).
  Auto-selecting by dictionary role alone is still not recommended.

## Bug 4 — house RENT divided by plot area: CONFIRMED, FIXED
77/129 house-rent rows used PLOT_AREA; example PUNE_IH_0072 (Pimpri) was
₹18,000 / 2,500 sqft plot = ₹7.20/sqft instead of ₹18,000 / 600 sqft built-up
= ₹30.00/sqft. House RENT target now prefers `builtup_area_sqft`
(`BUILTUP_AREA`, 90 rows), falling back to plot only when built-up is missing
(`PLOT_AREA_FALLBACK`, 39 rows). 38 rent rows have both areas; 17 changed value
(21 had plot = built-up). Applied in files 03, 06, 12; file 02/08 house-rent
medians and implied yields recomputed (Pimpri house yield 0.43% → 1.79%).
House SALE target unchanged; added `log_plot_area_sqft`, `log_builtup_area_sqft`,
`plot_area_missing`, `builtup_area_missing` for total `log_price` modelling.
Benchmark effect: Houses RENT grouped-CV MAPE median 48.8% → 45.8%,
ridge+ASR 36.7% → 34.4% (file 17 refreshed).

## Trap 5 — edge cases: ALL CONFIRMED, HANDLED
- **Stale deeds:** 25 flats in file 10 are pre-2024 registered transactions
  (2020:2, 2021:2, 2022:8, 2023:13). Added `transaction_year` + `is_stale_deed`
  to all listing files (03, 04–07, 10–13). Default current valuation to
  transaction_year >= 2024, or model stale deeds separately with time adjustment.
  `is_stale_deed=False` also covers missing dates — check `transaction_year`.
- **Pirangut/Bhugaon ASR:** `asr_relevant_rate_inr_per_sqft` is NaN on 34 flat
  rows and 13 shop rows (file 10/11; 35 flats in unified incl. 1 excluded row).
  Rows retained; added `asr_relevant_missing` indicator. Impute ASR strictly
  inside CV folds (train-fold statistic), never on the full dataset, never drop.
- **Unshrunk yields:** raw yields retained, plus empirical-Bayes-style
  zone-shrunk yields in files 02/08: `*_implied_gross_yield_pct_shrunk_zone`
  = w·locality + (1−w)·zone-median, w = n_eff/(n_eff+10),
  n_eff = min(rent_n, sale_n); weights in `*_yield_shrinkage_weight`.
  Aundh shop yield 15.53% (rent n=5) shrinks to 8.23%. Use shrunk yields for
  ranking/valuation inputs; k=10 is an explicit modelling choice, documented here.
- **Akurdi delay:** `median_reported_delay_months` is NaN because Akurdi has
  0 extended projects (lapsed share 32.1%, risk score 55.3). The raw median
  stays blank — it is undefined, not zero. Added
  `median_reported_delay_months_for_simulation` (explicit 0.0 for Akurdi) and
  `maharera_has_extended_projects` in files 01/02 and all listing files.
  Use the simulation column for UC possession-delay simulation.

## Validation
`14_qc_validation_report.csv` now has 27 checks (8 audit checks added), all PASS.
`00_manifest.csv` and `15_data_dictionary.csv` (1,440 rows) refreshed for new
columns. Row counts unchanged everywhere; no rows dropped, nothing imputed
in the datasets themselves.

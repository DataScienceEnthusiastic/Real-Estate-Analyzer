# Pune Real-Estate Final Datasets

Cleaned, joined, modelling-ready datasets built from the 8 uploaded CSVs
(2,926 listings across 43 Pune localities + geo/infra, eASR, MahaRERA and macro tables).
Extraction dates in source files: 18–19 Dec 2026.

## Start here

| File | Rows | Use it for |
|---|---:|---|
| `03_listings_unified_clean.csv` | 2,926 | One harmonised table for all assets (EDA, dashboards) |
| `10_flats_model_ready_ONLY.csv` | 1,467 | Flat price/rent modelling |
| `11_shops_model_ready_ONLY.csv` | 557 | Shop modelling |
| `12_houses_model_ready_ONLY.csv` | 428 | House modelling |
| `13_plots_model_ready_ONLY.csv` | 445 | Plot modelling |
| `01_locality_features_model_safe.csv` | 43 | Locality features safe to join onto listings |
| `08_locality_market_summary.csv` | 43 | Locality medians, yields, ASR ratios, ranks (**reference only — leakage if used as features**) |
| `02_locality_master_reference_with_market_medians.csv` | 43 | Everything locality-level in one table (reference) |
| `09_macro_quarterly_clean.csv` | 35 | Macro time series with base-segment-safe growth |
| `04–07_*_model_ready.csv` | all rows | Same as 10–13 but including excluded rows + reasons |
| `15_data_dictionary.csv` | 1,440 | Every column: role, definition, missing/unknown % |
| `14_qc_validation_report.csv` | 27 checks | Validation results (all PASS) |
| `18_safe_feature_allowlist.csv` | 124 | Explicit safe-X allowlist per model-ready file |
| `19_audit_corrections_2026-12-20.md` | — | Forensic-audit bugs verified + corrections applied |
| `starter_analysis.py` | — | Runnable baseline: grouped-CV median + ridge on flats |

## The 7 rules that keep you safe

1. **Never pool SALE and RENT.** `price_inr` is total price for SALE, monthly rent for RENT.
   Recommended target: `log_target_price_per_sqft`, modelled separately per asset × side.
2. **Always include `target_area_basis`.** Carpet / built-up / super-built-up / plot denominators
   are not interchangeable. House RENT uses built-up area (`BUILTUP_AREA`, 90 rows), falling back
   to plot only when built-up is missing (`PLOT_AREA_FALLBACK`, 39 rows). House SALE uses plot area,
   falling back to built-up when plot is missing. For house SALE total-price modelling use
   `log_price` with `log_plot_area_sqft` + `log_builtup_area_sqft` + missing indicators.
3. **Split by locality, not by row.** Use `cv_fold_grouped_by_locality` (5 folds, 43 localities).
   Random splits leak locality identity through geo/ASR/MahaRERA features.
4. **Do not join market medians onto listings.** Files 02/08 medians are computed from these
   listings; using them as features is target leakage. File 01 is the model-safe locality table.
5. **eASR is already unit-normalised** to INR/sqm and INR/sqft. (Source mixed ₹/sqm with
   ₹/sqft for Pirangut/Bhugaon and Tathawade/Thergaon — fixed here, do not re-derive from raw.)
6. **MahaRERA is pincode-level.** 411001, 411045, 411057 repeat across two localities
   (`maharera_shared_pincode`). Use shares/risk score; never sum project counts over 43 rows
   (true unique-pincode total = 10,679).
7. **NHB growth only within `nhb_segment_id`; RBI growth is continuous.** NHB rebased in
   2018-Q2 and 2026-Q1, so NHB QoQ/YoY are blank across breaks. RBI Pune HPI is one
   FY2022-23=100 series, so its QoQ/YoY run continuously across NHB breaks
   (2026-Q1 YoY +10.97%, Q2 +2.83%, Q3 +2.14%).

8. **Price-derived columns are labelled `TARGET_DERIVED_LEAKAGE_DO_NOT_USE_AS_FEATURE`**
   in the dictionary (price_lakh/crore, log_price, market_to_asr_ratio, annual_rent_inr,
   rent_per_sqft_month, gross_yield_pct_preleased, deposit_months_of_rent, etc.).
   Auto-selecting numeric features without excluding these leaks the target:
   adding just `market_to_asr_ratio` fakes flat SALE grouped-CV MAPE from 23.4% to 13.3%.
   See `16_leakage_audit.md` and `17_safe_benchmark_grouped_cv.csv` for safe benchmarks
   across all 7 asset x side segments. Use `18_safe_feature_allowlist.csv` as the explicit
   safe-X allowlist per model-ready file — do not auto-select features by dictionary role alone.

9. **Audit corrections (20 Dec 2026).** See `19_audit_corrections_2026-12-20.md`:
   `is_duplicate_candidate` fixed (16 True, not 2,926); RBI growth decoupled from NHB
   segments; house-rent denominator fixed; `is_stale_deed` added (25 pre-2024 flats —
   default current valuation to >= 2024); `asr_relevant_missing` flags Pirangut/Bhugaon
   (impute ASR inside CV folds only, never drop); zone-shrunk yields added to files 02/08
   (use `*_implied_gross_yield_pct_shrunk_zone`, raw yields are unshrunk small-n medians);
   `median_reported_delay_months_for_simulation` gives Akurdi an explicit 0.0
   (raw median stays blank — undefined with 0 extended projects).

## What was cleaned (and what was not invented)

- `NULL`/blank → blank (missing). `UNKNOWN` retained as an explicit category where the source
  stated it — unknown is information, not missingness.
- Booleans harmonised to `TRUE`/`FALSE`/`UNKNOWN` (source mixed YES/NO with true/false).
- Source names harmonised (`Housing` → `Housing.com`, `SquareYards` → `Square Yards`);
  original kept in `source_name_raw`.
- Areas converted to sqft (sqm ×10.7639, acre ×43,560); original value/unit retained.
- Building age ranges parsed to min/max/mid + censored flag (`10+` has no midpoint — not invented).
- BHK parsed to numeric (1 RK = 0.5). Floor ratio, deposit-months, maintenance/sqft,
  pre-leased gross yield/payback, price per guntha/acre derived deterministically.
- Locality features joined on the full key `(pincode, locality_name, pune_zone, jurisdiction)`:
  metro/CBD/airport/expressway distances, distance bands, effective metro after UC,
  water tier, normalised ASR + market-to-ASR ratio, MahaRERA shares + risk score.
- **Nothing was imputed.** Sparse fields (OC, maintenance, coordinates) stay missing with
  quality flags instead of fabricated values.

## Quality flags on every listing

- `is_model_ready` + `model_exclusion_reason` — placeholders (15), missing price/area,
  duplicate-secondary rows and implausible ₹/sqft are excluded from `*_ONLY` files, kept in `04–07`.
- `is_ppsf_outlier_review` — IQR outliers on log ₹/sqft. Flagged, **not** deleted:
  premium stock is real; winsorise or use robust loss if needed.
- `is_duplicate_candidate` — same locality+side+price+area as another row
  (possible cross-portal duplicate; IDs/URLs in source cannot prove it).
- `data_quality_score_0_100` — transparent completeness score (formula in dictionary).
- `weight_locality_balanced` — inverse-locality-count weights for locality-balanced
  estimates. Sampling was quota-based (~35 flats/locality), so unweighted means describe
  the sample, not Pune's market volume. There are no market-volume weights in the source.

## Known limitations (unchanged from source)

- No property-level coordinates — all geo features are locality-level.
- Asking prices dominate; only flats include registered transactions (228).
  Keep `observation_type` as a filter/feature.
- Plot NA status unknown for 82.5% (`na_verified`); shop pre-leased unknown for 80%;
  flat OC known for 4 rows. These cannot support compliance/yield conclusions beyond subsets.
- Locality medians in file 08 rest on small n (shops rent n=5/locality) — check
  `*_n` and `*_reliability` columns before ranking.

## Quick start

```python
import pandas as pd
flats = pd.read_csv("10_flats_model_ready_ONLY.csv")
sale = flats[flats.record_side == "SALE"]
print(sale.groupby("pune_zone")["target_price_per_sqft"].median())
# CV: train on cv_fold_grouped_by_locality != k, test on == k
```

Run `python starter_analysis.py` for a grouped-CV baseline (median vs ridge regression).

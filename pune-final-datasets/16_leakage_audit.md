# Pune final datasets — leakage audit + safe benchmark (20 Dec 2026)

## The trap I caught in my own package
The data dictionary (`15_data_dictionary.csv`) labels several **price-derived** columns
`FEATURE_OR_ATTRIBUTE` or `DERIVED` instead of target/leakage. If you auto-select numeric
"feature" columns, these leak the answer into the model and your CV score will look
far better than reality:

**Never use as features (all derived from the listing's own price/rent):**
`price_inr`, `price_lakh`, `price_crore`, `price_per_sqft`, `price_per_sqft_builtup`,
`price_per_sqft_plot`, `price_per_acre`, `price_per_guntha`, `log_price`,
`log_price_per_sqft`, `target_price_per_sqft`, `log_target_price_per_sqft`,
`market_to_asr_ratio` (= listing ₹/sqft ÷ ASR), `annual_rent_inr`, `rent_per_sqft_month`,
`rent_per_sqft_month_plot`, `deposit_months_of_rent`, `maintenance_per_sqft_month`,
`gross_yield_pct_preleased`, `payback_years_preleased`, `is_ppsf_outlier_review`
(computed from the target distribution).

Safe: area/BHK/floor/age/parking/furnishing, zone/jurisdiction/basis/status/source,
all geo distances, water tier, ASR rates themselves, MahaRERA shares/risk/delay.
(`asr_relevant_rate_inr_per_sqft` is safe — it's the government rate, not the listing price.
Only the *ratio* to it leaks.)

## Safe benchmark — grouped-by-locality CV, MAPE on ₹/sqft
Ridge on log target, median imputation + one-hot fitted inside each fold,
same `cv_fold_grouped_by_locality` folds as the package. Lower is better.

| Segment | n | Median baseline | Ridge (no ASR) | Ridge (+ ASR rate) |
|---|---:|---:|---:|---:|
| Flats SALE | 964 | 36.3% | 26.3% | **23.4%** |
| Flats RENT | 503 | 30.1% | 23.6% | **22.4%** |
| Shops SALE | 342 | 60.8% | **44.1%** | 45.3% |
| Shops RENT | 215 | 55.7% | 50.8% | **48.0%** |
| Houses SALE | 299 | 58.3% | 46.0% | **45.2%** |
| Houses RENT | 129 | 45.8% | 35.8% | **34.4%** |
| Plots SALE | 445 | 136.2% | **84.1%** | 86.6% |

Reading it:
- Flats are the only segment already predictable on unseen localities (~23%).
  ASR helps flats most; it does not help shops/plots sale.
- Plots are the hard problem: 84% MAPE even after modelling, median baseline 136%.
  With NA status unknown for 82.5% of plots and no property coordinates, locality
  features alone can't price land — expect gradient boosting to help only modestly here.
- Adding just the leaky `market_to_asr_ratio` drops flats SALE 23.4% → 13.3% and
  shops SALE 45.3% → 35.6% — that "improvement" is exactly the fake gain to avoid.

Reproduce: `pune_leakage_audit_benchmark.py` (same folder) →
`pune_safe_benchmark_2026-12-20.csv`.


Update (audit correction, 20 Dec 2026): house RENT target now uses built-up area when available; Houses RENT benchmark improved from 48.8%/36.7% (median/ridge+ASR) to 45.8%/34.4%. Dictionary roles for target-derived columns are now `TARGET_DERIVED_LEAKAGE_DO_NOT_USE_AS_FEATURE`; use `18_safe_feature_allowlist.csv` for explicit safe X columns.

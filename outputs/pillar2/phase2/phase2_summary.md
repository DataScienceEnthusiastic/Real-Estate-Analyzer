# Pillar 2 — Phase 2: Asset-Specific Hedonic Valuation, Diagnostics & Value-Trap Classifier

- **Generated (UTC):** `2026-12-26T06:30:03.443531+00:00`
- **RNG Seed:** `42`
- **CV Policy:** `LOCALITY_GROUPED_5FOLD_ONLY_RANDOM_KFOLD_BANNED`
- **Packages:** `sklearn=1.6.1`, `statsmodels=0.14.6`, `matplotlib=3.11.2`

> **Critical Limitations:** Data tells the story. In-sample shrunk locality residuals are **NOT** unseen-locality prediction errors. Flats ask-to-close ratio (`0.799`, CI `0.724–0.878`, 29 localities) is ecological, never a per-unit haircut. Houses implied yield is LOW trust (`1.96%` total-basis vs `2.99%` builtup-ppsf, `τ=0.000`). Diagnostic `p < 0.05` values are warnings only, never proof of model adequacy or failure. Trust-tier and trap thresholds are **`POLICY`**, not empirical truths.

## Diagnostic Status Table
| Check | Status | Metric |
|---|---|---|
| Leakage allowlist enforcement (LeakageError) | **PASS** | 18_safe_feature_allowlist.csv enforced; zero target/reference cols in X |
| Locality-grouped 5-fold CV disjointness | **PASS** | LOCALITY_GROUPED_5FOLD_ONLY_RANDOM_KFOLD_BANNED; zero locality overlap across folds |
| In-fold EB shrinkage refit | **PASS** | eb_shrink() refit inside every fold; full-sample EB never joined |
| Quantile monotonicity P10 <= P50 <= P90 | **PASS** | Pointwise sorted ordering enforced on all 7 segments |
| Conformal widening triggered (OOF 80% cov < 70%) | **PASS** | None |
| Low-confidence wide prediction bands (>2.2×) | **WARN** | Shops_SALE, Shops_RENT, Houses_SALE_builtup, Houses_RENT, Plots_SALE |
| Temporal holdout coverage | **REPORT** | Flats SALE evaluated (small pre-2026 n=29); all others TEMPORAL_NA_CROSS_SECTIONAL |
| Houses SALE basis & yield warning | **WARN** | Primary=builtup_ppsf (n=209); 90 rows excluded; Houses yield LOW trust |
| ABSTAIN locality-segment assignments (POLICY) | **REPORT** | 41 / 296 locality-segment rows assigned ABSTAIN |
| Plots / thin-market uncertainty | **WARN** | Plots_SALE primary MAPE=85.3% (above ABSTAIN policy cap 65%) |

## 1. Per-Segment Estimands & Primary Grouped-CV vs. Safe Benchmark
| Segment | Estimand | n (Loc) | Primary Model | Primary MAPE % | MdAPE % | R² (log) | Benchmark MAPE % | Δ vs Bench | Temporal Holdout |
|---|---|---:|---|---:|---:|---:|---:|---:|---|
| Flats_RENT | `ASKING_BASIS_FAIR_VALUE_WITH_OBS_TYPE_FE` | 501 (43) | `ridge_fe` | 22.39% | 17.28% | 0.395 | 22.4% (ridge_with_ASR) | -0.01 pp | `TEMPORAL_NA_CROSS_SECTIONAL` |
| Flats_SALE_recent | `ASKING_BASIS_FAIR_VALUE_WITH_OBS_TYPE_FE` | 928 (43) | `gbr` | 23.30% | 16.94% | 0.506 | 23.4% (ridge_with_ASR) | -0.10 pp | `EVALUATED_SMALL_TRAIN_N_WARNING` |
| Houses_RENT | `ASKING_PRICE_BASIS_ONLY` | 129 (43) | `ridge_fe` | 36.30% | 28.79% | 0.283 | 34.4% (ridge_with_ASR) | +1.90 pp | `TEMPORAL_NA_CROSS_SECTIONAL` |
| Houses_SALE_builtup | `ASKING_PRICE_BASIS_ONLY` | 209 (43) | `gbr` | 50.13% | 34.00% | 0.205 | 45.2% (ridge_with_ASR) | +4.93 pp | `TEMPORAL_NA_CROSS_SECTIONAL` |
| Plots_SALE | `ASKING_PRICE_BASIS_ONLY` | 445 (38) | `gbr` | 85.28% | 39.50% | 0.319 | 84.1% (ridge_no_ASR) | +1.18 pp | `TEMPORAL_NA_CROSS_SECTIONAL` |
| Shops_RENT | `ASKING_PRICE_BASIS_ONLY` | 215 (43) | `ridge_no_asr` | 55.46% | 38.84% | 0.035 | 48.0% (ridge_with_ASR) | +7.46 pp | `TEMPORAL_NA_CROSS_SECTIONAL` |
| Shops_SALE | `ASKING_PRICE_BASIS_ONLY` | 342 (43) | `gbr` | 51.04% | 34.43% | 0.187 | 44.1% (ridge_no_ASR) | +6.94 pp | `TEMPORAL_NA_CROSS_SECTIONAL` |

### Houses SALE Sensitivity (Common-Basis Built-up ppsf vs. Total Price)
- **PRIMARY (`Houses_SALE_builtup`, n=209, 90 rows lacking `builtup_area_sqft` excluded from primary):** log built-up ppsf.
- **SENSITIVITY (`Houses_SALE_total_price`, n=299):** Ridge grouped-CV MAPE=55.34%, MdAPE=35.46%, R²(log)=0.608.

### Single-Basis Sensitivity (No Silent SBA↔Carpet Conversion)
- **Flats_SALE_recent:** `UNKNOWN` basis rows kept in primary=33; single-basis (`RERA_CARPET`) n=561, Ridge grouped-CV MAPE=22.11%.
- **Flats_RENT:** `UNKNOWN` basis rows kept in primary=38; single-basis (`RERA_CARPET`) n=208, Ridge grouped-CV MAPE=28.34%.
- **Shops_SALE:** `UNKNOWN` basis rows kept in primary=0; single-basis (`RERA_CARPET`) n=300, Ridge grouped-CV MAPE=48.96%.
- **Shops_RENT:** `UNKNOWN` basis rows kept in primary=0; single-basis (`RERA_CARPET`) n=203, Ridge grouped-CV MAPE=64.44%.
- **Houses_SALE_builtup:** `UNKNOWN` basis rows kept in primary=0; single-basis (`BUILTUP_AREA`) n=209, Ridge grouped-CV MAPE=56.77%.
- **Houses_RENT:** `UNKNOWN` basis rows kept in primary=0; single-basis (`BUILTUP_AREA`) n=90, Ridge grouped-CV MAPE=37.18%.
- **Plots_SALE:** `UNKNOWN` basis rows kept in primary=0; single-basis (`PLOT_AREA`) n=445, Ridge grouped-CV MAPE=100.65%.

## 2. Flats Observation-Type Effect & SE Comparison (Naive vs. HC3 vs. Locality-Cluster)
- **Flats_SALE_recent (`observation_type_VERIFIED_LISTING`):** log coef=`+0.1000` (`+10.5%` vs `REGISTERED_TRANSACTION`; asking/reg cluster 95% CI mult `1.018–1.200`), SE naive=`0.0316` / HC3=`0.0347` / cluster(`43`) =`0.0406`. *Term 'observation_type_VERIFIED_LISTING' compares ASKING vs REGISTERED_TRANSACTION (implied registered/asking multiplier=0.905). Predictions issued strictly on ASKING basis (observation_type=VERIFIED_LISTING).*
- **Flats_RENT (`observation_type_VERIFIED_LISTING`):** log coef=`-0.0029` (`-0.3%` vs `REGISTERED_TRANSACTION`; asking/reg cluster 95% CI mult `0.884–1.125`), SE naive=`0.0537` / HC3=`0.0617` / cluster(`43`) =`0.0597`. *Term 'observation_type_VERIFIED_LISTING' compares ASKING vs REGISTERED_TRANSACTION (implied registered/asking multiplier=1.003). Predictions issued strictly on ASKING basis (observation_type=VERIFIED_LISTING).*

## 3. Quantile Coverage & Conformal Prediction Bands (`P10 / P50 / P90`)
| Segment | Raw 80% Cov | Conformal Widened | Final 80% Cov | Med Width (P90/P10) | OOF Unseen SD | Phase 1.5 Within-Loc SD | Status |
|---|---:|---|---:|---:|---:|---:|---|
| Flats_SALE_recent | 78.1% | False | 78.1% | 2.11× | 0.291 | 0.276 | `CALIBRATED_OK` |
| Flats_RENT | 78.4% | False | 78.4% | 2.01× | 0.276 | 0.229 | `CALIBRATED_OK` |
| Shops_SALE | 78.4% | False | 78.4% | 4.22× | 0.563 | 0.459 | `LOW_CONFIDENCE_WIDE_BAND` |
| Shops_RENT | 79.1% | False | 79.1% | 4.29× | 0.611 | 0.410 | `LOW_CONFIDENCE_WIDE_BAND` |
| Houses_SALE_builtup | 73.7% | False | 73.7% | 4.35× | 0.566 | 0.463 | `LOW_CONFIDENCE_WIDE_BAND` |
| Houses_RENT | 72.1% | False | 72.1% | 2.95× | 0.419 | 0.347 | `LOW_CONFIDENCE_WIDE_BAND` |
| Plots_SALE | 79.1% | False | 79.1% | 7.80× | 0.773 | 0.533 | `LOW_CONFIDENCE_WIDE_BAND` |

## 4. Value-Trap Sensitivity & Trust Tiers (`POLICY` Thresholds)
| Segment | Localities | Trap @ z≤-0.8 | Trap @ z≤-1.0 | Trap @ z≤-1.25 | HIGH | MEDIUM | LOW | ABSTAIN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Flats_RENT | 43 | 0 | 0 | 0 | 0 | 20 | 23 | 0 |
| Flats_SALE_recent | 43 | 6 | 3 | 2 | 3 | 13 | 27 | 0 |
| Houses_RENT | 43 | 0 | 0 | 0 | 0 | 0 | 43 | 0 |
| Houses_SALE_builtup | 43 | 0 | 0 | 0 | 0 | 0 | 40 | 3 |
| Plots_SALE | 38 | 0 | 0 | 0 | 0 | 0 | 0 | 38 |
| Shops_RENT | 43 | 0 | 0 | 0 | 0 | 0 | 43 | 0 |
| Shops_SALE | 43 | 0 | 0 | 0 | 0 | 0 | 43 | 0 |

## 5. Policy Thresholds Reference
```json
{
  "label": "POLICY",
  "abstain_cv_mape_pct": 65.0,
  "low_cv_mape_pct": 40.0,
  "medium_cv_mape_pct": 25.0,
  "abstain_min_n_local": 3,
  "low_min_n_local": 6,
  "medium_min_n_local": 15,
  "flag_thin_n_lt": 5,
  "flag_wide_band_ratio_gt": 2.2,
  "flag_basis_mix_share_gt": 0.25,
  "flag_reg_share_gt": 0.25,
  "flag_maharera_risk_ge": 65.0,
  "flag_maharera_lapsed_ge": 0.25,
  "flag_plot_unknown_na_share_gt": 0.75
}
```

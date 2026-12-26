# Pillar 2 — Phase 2.1: Asset-Specific Hedonic Valuation, Diagnostics & Value-Trap Classifier

- **Generated (UTC):** `2026-12-26T20:15:04.467474+00:00`
- **RNG Seed:** `42`
- **CV Policy:** `LOCALITY_GROUPED_5FOLD_ONLY_RANDOM_KFOLD_BANNED` (inner `RidgeCV` tuning uses `GroupKFold` on locality; zero row-level CV anywhere)
- **Packages:** `sklearn=1.6.1`, `statsmodels=0.14.6`, `matplotlib=3.11.2`

> **Critical Limitations:** Data tells the story. Locality residuals & trap scores use **OOF primary-model residuals** (asking-basis adjusted for Flats), NOT in-sample OLS fits. Flats ask-to-close ratio (`0.799`, CI `0.724–0.878`, `29` localities; loaded from `U:/Projects_version2/real_estate/outputs/pillar2/phase1/phase1_priors.json`) is ecological, never a per-unit haircut. Diagnostic `p < 0.05` values are warnings only, never proof of adequacy or failure. Trust-tier and trap thresholds are **`POLICY`**, not empirical truths.

## Diagnostic Status Table
| Check | Status | Metric |
|---|---|---|
| Leakage allowlist enforcement (LeakageError) | **PASS** | 18_safe_feature_allowlist.csv enforced; zero target/reference cols in X |
| Locality-grouped 5-fold CV disjointness | **PASS** | LOCALITY_GROUPED_5FOLD_ONLY_RANDOM_KFOLD_BANNED; inner RidgeCV uses GroupKFold on locality |
| In-fold EB shrinkage refit | **PASS** | eb_shrink() refit inside every fold; full-sample EB never joined |
| MixedLM convergence across segments | **WARN** | 0 / 7 segments converged all folds; non-converged folds fall back to Ridge(alpha=10) |
| Quantile monotonicity P10 <= P50 <= P90 | **PASS** | QuantileRegressor(solver=highs,alpha=0.05) pointwise sorted ordering enforced on all 7 segments |
| Conformal widening triggered (OOF 80% cov < 77%) | **WARN** | Houses_SALE_builtup, Houses_RENT |
| Low-confidence wide prediction bands (>2.2×) | **WARN** | Shops_SALE, Shops_RENT, Plots_SALE |
| Trap ABSTAIN_TAU_ZERO segments (OOF EB tau=0) | **PASS** | None |
| Temporal holdout coverage | **REPORT** | Flats SALE evaluated (small pre-2026 n=29, GroupKFold RidgeCV); all others TEMPORAL_NA_CROSS_SECTIONAL |
| Houses SALE basis & yield warning | **WARN** | Primary=builtup_ppsf (n=209); 90 rows excluded; Houses yield LOW trust |
| ABSTAIN locality-segment assignments (POLICY) | **REPORT** | 41 / 296 locality-segment rows assigned ABSTAIN |
| Plots / thin-market uncertainty | **WARN** | Plots_SALE primary MAPE=85.3% (above ABSTAIN policy cap 65%) |

## 1. Per-Segment Estimands & Primary Grouped-CV vs. Safe Benchmark
| Segment | Estimand | n (Loc) | Primary Model | Primary MAPE % | MdAPE % | R² (log) | Benchmark MAPE % | Δ vs Bench | Temporal Holdout |
|---|---|---:|---|---:|---:|---:|---:|---:|---|
| Flats_RENT | `ASKING_BASIS_FAIR_VALUE_WITH_OBS_TYPE_FE` | 501 (43) | `ridge_fe` | 21.98% | 18.00% | 0.425 | 22.4% (ridge_with_ASR) | -0.42 pp | `TEMPORAL_NA_CROSS_SECTIONAL` |
| Flats_SALE_recent | `ASKING_BASIS_FAIR_VALUE_WITH_OBS_TYPE_FE` | 928 (43) | `ridge_fe` | 22.34% | 16.31% | 0.551 | 23.4% (ridge_with_ASR) | -1.06 pp | `EVALUATED_SMALL_TRAIN_N_WARNING` |
| Houses_RENT | `ASKING_PRICE_BASIS_ONLY` | 129 (43) | `mixed_lm` | 36.16% | 29.32% | 0.275 | 34.4% (ridge_with_ASR) | +1.76 pp | `TEMPORAL_NA_CROSS_SECTIONAL` |
| Houses_SALE_builtup | `ASKING_PRICE_BASIS_ONLY` | 209 (43) | `gbr` | 50.13% | 34.00% | 0.205 | 45.2% (ridge_with_ASR) | +4.93 pp | `TEMPORAL_NA_CROSS_SECTIONAL` |
| Plots_SALE | `ASKING_PRICE_BASIS_ONLY` | 445 (38) | `gbr` | 85.28% | 39.50% | 0.319 | 84.1% (ridge_no_ASR) | +1.18 pp | `TEMPORAL_NA_CROSS_SECTIONAL` |
| Shops_RENT | `ASKING_PRICE_BASIS_ONLY` | 215 (43) | `ridge_no_asr` | 54.79% | 37.91% | 0.080 | 48.0% (ridge_with_ASR) | +6.79 pp | `TEMPORAL_NA_CROSS_SECTIONAL` |
| Shops_SALE | `ASKING_PRICE_BASIS_ONLY` | 342 (43) | `gbr` | 51.04% | 34.43% | 0.187 | 44.1% (ridge_no_ASR) | +6.94 pp | `TEMPORAL_NA_CROSS_SECTIONAL` |

### Worse-Than-Benchmark Disclosures
- **Houses_RENT (+1.76 pp):** Tiny sample (n=129 across 43 localities) with inner GroupKFold tuning over broader SAFE_X categorical/numeric set.
- **Houses_SALE_builtup (+4.93 pp):** Evaluated on common-basis built-up subset (n=209) vs full benchmark (n=299) with higher per-sqft heterogeneity.
- **Plots_SALE (+1.18 pp):** Extreme unmodeled heterogeneity (NA/frontage/FSI not in SAFE_X) and skew inflating MAPE above 84% benchmark.
- **Shops_RENT (+6.79 pp):** Small n (215) with unmodeled main-road/pre-leased attributes and wide dispersion; RidgeCV uses inner GroupKFold.
- **Shops_SALE (+6.94 pp):** Wide commercial heterogeneity (s²_pool=0.266) and unmodeled frontage/floor/footfall attributes outside SAFE_X.

### MixedLM Convergence Disclosure (Non-Converged Folds → Deterministic `Ridge(alpha=10)` Fallback)
| Segment | Folds Converged | All Converged |
|---|---:|---|
| Flats_RENT | 1/5 | False |
| Flats_SALE_recent | 0/5 | False |
| Houses_RENT | 0/5 | False |
| Houses_SALE_builtup | 0/5 | False |
| Plots_SALE | 0/5 | False |
| Shops_RENT | 0/5 | False |
| Shops_SALE | 0/5 | False |

### Houses SALE Sensitivity (Common-Basis Built-up ppsf vs. Total Price)
- **PRIMARY (`Houses_SALE_builtup`, n=209, 90 rows lacking `builtup_area_sqft` excluded from primary):** log built-up ppsf.
- **SENSITIVITY (`Houses_SALE_total_price`, n=299):** Ridge grouped-CV MAPE=54.72%, MdAPE=33.88%, R²(log)=0.612.

### Single-Basis Sensitivity (No Silent SBA↔Carpet Conversion)
- **Flats_SALE_recent:** `UNKNOWN` basis rows kept in primary=33; single-basis (`RERA_CARPET`) n=561, Ridge grouped-CV MAPE=20.19%.
- **Flats_RENT:** `UNKNOWN` basis rows kept in primary=38; single-basis (`RERA_CARPET`) n=208, Ridge grouped-CV MAPE=25.26%.
- **Shops_SALE:** `UNKNOWN` basis rows kept in primary=0; single-basis (`RERA_CARPET`) n=300, Ridge grouped-CV MAPE=48.63%.
- **Shops_RENT:** `UNKNOWN` basis rows kept in primary=0; single-basis (`RERA_CARPET`) n=203, Ridge grouped-CV MAPE=54.72%.
- **Houses_SALE_builtup:** `UNKNOWN` basis rows kept in primary=0; single-basis (`BUILTUP_AREA`) n=209, Ridge grouped-CV MAPE=50.43%.
- **Houses_RENT:** `UNKNOWN` basis rows kept in primary=0; single-basis (`BUILTUP_AREA`) n=90, Ridge grouped-CV MAPE=37.18%.
- **Plots_SALE:** `UNKNOWN` basis rows kept in primary=0; single-basis (`PLOT_AREA`) n=445, Ridge grouped-CV MAPE=105.29%.

## 2. Flats Observation-Type Effect & SE Comparison (Naive vs. HC3 vs. Locality-Cluster)
- **Flats_SALE_recent (`observation_type_VERIFIED_LISTING`):** log coef=`+0.1000` (`+10.5%` vs `REGISTERED_TRANSACTION`; asking/reg cluster 95% CI mult `1.018–1.200`), SE naive=`0.0316` / HC3=`0.0347` / cluster(`43`) =`0.0406`. *Term 'observation_type_VERIFIED_LISTING' compares ASKING vs REGISTERED_TRANSACTION (implied registered/asking multiplier=0.905). Predictions issued strictly on ASKING basis (observation_type=VERIFIED_LISTING).*
- **Flats_RENT (`observation_type_VERIFIED_LISTING`):** log coef=`-0.0029` (`-0.3%` vs `REGISTERED_TRANSACTION`; asking/reg cluster 95% CI mult `0.884–1.125`), SE naive=`0.0537` / HC3=`0.0617` / cluster(`43`) =`0.0597`. *Term 'observation_type_VERIFIED_LISTING' compares ASKING vs REGISTERED_TRANSACTION (implied registered/asking multiplier=1.003). Predictions issued strictly on ASKING basis (observation_type=VERIFIED_LISTING).*

## 3. Quantile Coverage & Cross-Conformal Prediction Bands (`P10 / P50 / P90`)
- **Quantile Estimator:** **`QuantileRegressor`**-based (`solver="highs"`, `alpha=0.05`, pointwise monotonicity enforced). Cross-conformal widening triggers when raw OOF 80% coverage `< 77%`.

| Segment | Raw 80% Cov | Conformal Widened | Final 80% Cov | Pad (log med) | Med Width (P90/P10) | OOF Unseen SD | Phase 1.5 Within-Loc SD | Status |
|---|---:|---|---:|---:|---:|---:|---:|---|
| Flats_SALE_recent | 78.1% | False | 78.1% | 0.000 | 2.11× | 0.277 | 0.276 | `CALIBRATED_OK` |
| Flats_RENT | 78.4% | False | 78.4% | 0.000 | 2.01× | 0.269 | 0.229 | `CALIBRATED_OK` |
| Shops_SALE | 78.4% | False | 78.4% | 0.000 | 4.22× | 0.563 | 0.459 | `LOW_CONFIDENCE_WIDE_BAND` |
| Shops_RENT | 79.1% | False | 79.1% | 0.000 | 4.29× | 0.597 | 0.410 | `LOW_CONFIDENCE_WIDE_BAND` |
| Houses_SALE_builtup | 73.7% | True | 81.8% | 0.138 | 5.93× | 0.566 | 0.463 | `CONFORMAL_WIDENED` |
| Houses_RENT | 72.1% | True | 81.4% | 0.075 | 3.45× | 0.421 | 0.347 | `CONFORMAL_WIDENED` |
| Plots_SALE | 79.1% | False | 79.1% | 0.000 | 7.80× | 0.773 | 0.533 | `LOW_CONFIDENCE_WIDE_BAND` |

## 4. Value-Trap Sensitivity & Trust Tiers (OOF Primary Asking-Basis Residuals; `POLICY` Thresholds)
| Segment | Localities | EB τ_resid | Trap @ z≤-0.8 | Trap @ z≤-1.0 | Trap @ z≤-1.25 | ABSTAIN_TAU_ZERO | HIGH | MEDIUM | LOW | ABSTAIN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Flats_RENT | 43 | 0.1184 | 7 | 5 | 2 | 0 | 0 | 20 | 23 | 0 |
| Flats_SALE_recent | 43 | 0.1257 | 9 | 7 | 4 | 0 | 3 | 13 | 27 | 0 |
| Houses_RENT | 43 | 0.1386 | 0 | 0 | 0 | 0 | 0 | 0 | 43 | 0 |
| Houses_SALE_builtup | 43 | 0.3098 | 4 | 4 | 2 | 0 | 0 | 0 | 40 | 3 |
| Plots_SALE | 38 | 0.3358 | 2 | 1 | 1 | 0 | 0 | 0 | 0 | 38 |
| Shops_RENT | 43 | 0.3137 | 4 | 2 | 2 | 0 | 0 | 0 | 43 | 0 |
| Shops_SALE | 43 | 0.2364 | 5 | 2 | 0 | 0 | 0 | 0 | 43 | 0 |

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

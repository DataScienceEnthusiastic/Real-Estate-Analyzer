# Pillar 2 — Phase 1.5.1: Calibration Priors & Phase 1 Hardening

- **Generated (UTC):** `2026-12-25T21:15:59.040463+00:00`
- **RNG Seed:** `42`
- **Packages:** `sklearn=1.6.1`, `statsmodels=0.14.6`, `matplotlib=3.11.2`
- **CV Policy:** `DO_NOT_JOIN_FULL_SAMPLE_INTO_CV` (use fold-safe `eb_shrink()` inside CV loops)

## Diagnostic Status Table
| Check | Status | Metric |
|---|---|---|
| optimizer-convergence-not-adequacy (Phase 1 hardening) | **REPORT** | Renamed from adequacy check; Student-t bounded to df <= 100 |
| Student-t df cap reached (approx_normal_log_scale) | **REPORT** | Shops_RENT, Houses_RENT |
| Full-sample EB leakage guard | **PASS** | All rows tagged DO_NOT_JOIN_FULL_SAMPLE_INTO_CV; fold-safe eb_shrink() provided |
| Phase 1 yield k-grid sensitivity classification | **REPORT** | SENSITIVITY_ONLY |
| Within-locality dispersion provenance | **PASS** | COMPUTED_FROM_10_13_MODEL_READY_ONLY_SUPERSEDES_V1_PIPE |
| Aundh shops ecological implied-yield shrinkage sanity | **REPORT** | raw=10.41% -> EB(pooled)=5.43%, EB(local)=5.56% |
| NHB macro effective sample size warning | **WARN** | n_eff_mean / se_mean_ar_pct: Pune=2.03 (2.01%), PCMC=1.09 (2.82%), Chakan=1.81 (3.12%) |
| RBI non-overlapping annual offset stability | **WARN** | UNSTABLE_TINY_OFFSET_N: 0.91%–5.55% (n/offset=[4, 4, 3, 3]) |
| Houses implied yield common-basis correction | **PASS** | PRIMARY=LOG_TOTAL_ANNUAL_RENT_TO_TOTAL_PRICE_COMMON_BASIS (med EB pooled=1.96%, n_sale=299, n_rent=129) |
| Flats estimand mixture disclosure | **REPORT** | Flats_SALE_recent=796+132, Flats_RENT=443+58 (ASKING_PLUS_RECENT_REGISTERED_MIXTURE) |

## 1. DerSimonian-Laird EB Variance Decomposition (7 Segments)
> **Estimand Note:** `Flats_SALE_recent` and `Flats_RENT` are **`ASKING_PLUS_RECENT_REGISTERED_MIXTURE`** (exact counts below). `Houses_SALE_total` is **log total INR price (`LOG_TOTAL_PRICE_INR_NOT_PER_SQFT`)** — NOT price/sqft.

| Segment | Estimand | Total (List+Reg) | Groups | s²_pool | τ²_DL | ICC | s² min–max | s² CV |
|---|---|---|---:|---:|---:|---:|---|---:|
| Flats_SALE_recent | `ASKING_PLUS_RECENT_REGISTERED_MIXTURE` | 928 (796+132) | 43 | 0.0865 | 0.0869 | 0.501 | 0.0133–0.2751 | 0.65 |
| Flats_RENT | `ASKING_PLUS_RECENT_REGISTERED_MIXTURE` | 501 (443+58) | 43 | 0.0651 | 0.0627 | 0.491 | 0.0206–0.2227 | 0.60 |
| Shops_SALE | `VERIFIED_LISTING_LOG_UNIT_VALUE` | 342 (342+0) | 43 | 0.2661 | 0.1257 | 0.321 | 0.0126–0.9632 | 0.72 |
| Shops_RENT | `VERIFIED_LISTING_LOG_UNIT_VALUE` | 215 (215+0) | 43 | 0.2446 | 0.1457 | 0.373 | 0.0082–0.8192 | 0.76 |
| Houses_SALE_total | `LOG_TOTAL_PRICE_INR_NOT_PER_SQFT` | 299 (299+0) | 43 | 0.4924 | 0.4121 | 0.456 | 0.0154–1.7953 | 0.85 |
| Houses_RENT | `VERIFIED_LISTING_LOG_UNIT_VALUE` | 129 (129+0) | 43 | 0.1656 | 0.0801 | 0.326 | 0.0083–0.7536 | 0.89 |
| Plots_SALE | `VERIFIED_LISTING_LOG_UNIT_VALUE` | 445 (445+0) | 38 | 0.4985 | 0.4033 | 0.447 | 0.0469–2.0097 | 1.05 |

## 2. EB Log-Implied Yield (`IMPLIED_ECOLOGICAL_LOG_RATIO_NOT_PROPERTY_PAIRED`)
- **Variance Estimator Role:** Pooled within-locality variance = **`PRIMARY`**; locality-specific variance = **`SENSITIVITY`**.
- **Aundh Shops Sanity:** raw=10.41% (n_sale=8, n_rent=5) → EB pooled/PRIMARY=5.43% (w=0.156), EB local/SENSITIVITY=5.56% (w=0.193)
- **Pre-leased Shops Benchmark (n=63):** median=4.30%, mean=4.30%

| Asset | Primary Basis | n_loc | Pooled-var (PRIMARY) τ | Pooled-var med EB % | Loc-var (SENSITIVITY) τ | Loc-var med EB % |
|---|---|---:|---:|---:|---:|---:|
| flats | `PPSF_MONTHLY_X12_VS_SALE_PPSF` | 43 | 0.1078 | 3.43% | 0.1051 | 3.43% |
| shops | `PPSF_MONTHLY_X12_VS_SALE_PPSF` | 43 | 0.1233 | 4.85% | 0.2042 | 4.85% |
| houses | `LOG_TOTAL_ANNUAL_RENT_TO_TOTAL_PRICE_COMMON_BASIS` | 43 | 0.3135 | 1.96% | 0.3461 | 2.03% |

### Yield Basis Sensitivity (ppsf vs. Total Annual Ratio)
| Asset | Basis | n_loc | n_sale | n_rent | Raw med % | EB Pooled med % | μ_RE % | τ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| flats | `ppsf_monthly_x12 (PRIMARY)` | 43 | 928 | 501 | 3.42% | 3.43% | 3.44% | 0.1078 |
| flats | `total_annual_ratio (SENSITIVITY)` | 43 | 928 | 501 | 3.51% | 3.41% | 3.41% | 0.0000 |
| shops | `ppsf_monthly_x12 (PRIMARY)` | 43 | 342 | 215 | 5.06% | 4.85% | 4.81% | 0.1233 |
| shops | `total_annual_ratio (SENSITIVITY)` | 43 | 342 | 215 | 4.96% | 5.49% | 5.51% | 0.0714 |
| houses | `total_annual_ratio (PRIMARY)` | 43 | 299 | 129 | 2.12% | 1.96% | 1.91% | 0.3135 |
| houses | `builtup_only_ppsf (SENSITIVITY)` | 43 | 209 | 90 | 3.07% | 2.99% | 2.99% | 0.0000 |
| houses | `mixed_target_ppsf (LEGACY_WARNING)` | 43 | 299 | 129 | 2.80% | 2.77% | 2.76% | 0.1359 |

## 3. Macro Volatility Methods & AR(1)-Adjusted Effective Sample Sizes
> **Warning:** `overlapping_yoy_sd_pct` is the SD of overlapping 4-quarter changes (NOT i.i.d. annual volatility). Naive `sd_q * sqrt(4)` has been **removed**; `ar1_4q_sum_sd_pct` uses the exact AR(1) 4-quarter sum variance factor.

| Corridor | n_yoy | μ_yoy % | Ovlp YoY SD % | Non-Ovlp Range % (n/offset) | Flag | AR(1)_yoy | n_eff_mean | n_eff_var | SE_ρ | SE_mean_AR % | sd_q % | AR(1)_q | AR(1) 4Q-Sum SD % |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nhb_pune | 27 | 4.06 | 2.86 | 2.74–3.49 (7/7/7/6) | `STABLE_DESCRIPTIVE` | 0.860 | 2.03 | 4.04 | 0.0982 | 2.01 | 0.96 | 0.460 | 2.68 |
| nhb_pcmc | 27 | 2.35 | 2.96 | 3.02–3.29 (7/7/7/6) | `STABLE_DESCRIPTIVE` | 0.922 | 1.09 | 2.19 | 0.0745 | 2.82 | 0.98 | 0.548 | 2.90 |
| nhb_chakan | 27 | 2.03 | 4.19 | 3.79–5.28 (7/7/7/6) | `STABLE_DESCRIPTIVE` | 0.875 | 1.81 | 3.60 | 0.0933 | 3.12 | 1.40 | 0.492 | 4.00 |
| rbi_pune | 14 | 3.86 | 2.68 | 0.91–5.55 (4/4/3/3) | `UNSTABLE_TINY_OFFSET_N` | 0.016 | 13.55 | 13.99 | 0.2672 | 0.73 | 2.16 | -0.606 | 2.55 |

## 4. Within-Locality Dispersion Summary (10–13 ONLY, incl. Houses Common-Basis ppsf)
| Segment | Value Basis | n_obs | Localities (n≥2) | med log-SD | med 1.4826×MAD |
|---|---|---:|---:|---:|---:|
| Flats_SALE_recent | `LOG_PRICE_PER_SQFT_MIXTURE` | 928 | 43 | 0.2761 | 0.2330 |
| Flats_RENT | `LOG_PRICE_PER_SQFT_MIXTURE` | 501 | 43 | 0.2286 | 0.2056 |
| Shops_SALE | `LOG_UNIT_VALUE_PER_SQFT` | 342 | 43 | 0.4591 | 0.3669 |
| Shops_RENT | `LOG_UNIT_VALUE_PER_SQFT` | 215 | 43 | 0.4101 | 0.3515 |
| Houses_SALE_total | `LOG_TOTAL_PRICE_INR_NOT_PER_SQFT` | 299 | 43 | 0.5785 | 0.4858 |
| Houses_RENT | `LOG_UNIT_VALUE_PER_SQFT` | 129 | 43 | 0.3472 | 0.1980 |
| Plots_SALE | `LOG_UNIT_VALUE_PER_SQFT` | 445 | 38 | 0.5329 | 0.3446 |
| Houses_SALE_builtup_ppsf | `LOG_PRICE_PER_SQFT_BUILTUP_ONLY` | 209 | 42 | 0.4628 | 0.3183 |
| Houses_SALE_plot_ppsf | `LOG_PRICE_PER_SQFT_PLOT_ONLY` | 207 | 40 | 0.3616 | 0.3041 |

## 5. Phase 1 Hardening (Student-t df ≤ 100 Cap & KS Effect Size)
- Phase 1 convergence flag renamed strictly to **`optimizer-convergence-not-adequacy`**.
- Phase 1 yield `k`-grid sensitivity marked strictly **`SENSITIVITY_ONLY`**.

| Segment | t df (≤100) | Note | KS D (Lognorm) | √n·D (Label) | KS D (Gamma) | √n·D (Label) |
|---|---:|---|---:|---|---:|---|
| Flats_SALE_recent | 12.21 | finite_heavy_tail_log_scale | 0.0359 | 1.09 (small) | 0.0352 | 1.07 (small) |
| Flats_RENT | 15.82 | finite_heavy_tail_log_scale | 0.0274 | 0.61 (negligible) | 0.0459 | 1.03 (small) |
| Shops_SALE | 40.19 | finite_heavy_tail_log_scale | 0.0330 | 0.61 (negligible) | 0.0396 | 0.73 (negligible) |
| Shops_RENT | 100.00 | approx_normal_log_scale | 0.0556 | 0.81 (small) | 0.0977 | 1.43 (moderate) |
| Houses_SALE_total | 14.85 | finite_heavy_tail_log_scale | 0.0450 | 0.78 (negligible) | 0.1013 | 1.75 (large) |
| Houses_RENT | 100.00 | approx_normal_log_scale | 0.0582 | 0.66 (negligible) | 0.0582 | 0.66 (negligible) |
| Plots_SALE | 22.66 | finite_heavy_tail_log_scale | 0.0673 | 1.42 (moderate) | 0.0407 | 0.86 (small) |

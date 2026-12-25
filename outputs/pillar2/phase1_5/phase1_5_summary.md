# Pillar 2 — Phase 1.5: Calibration Priors & Phase 1 Hardening

- **Generated (UTC):** `2026-12-25T20:56:31.349022+00:00`
- **RNG Seed:** `42`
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
| NHB macro effective sample size warning | **WARN** | n_eff_mean: Pune=2.03, PCMC=1.09, Chakan=1.81 |

## 1. DerSimonian-Laird EB Variance Decomposition (7 Segments)
| Segment | Groups | s²_pool | τ²_DL | ICC | s² min–max | s² CV |
|---|---:|---:|---:|---:|---|---:|
| Flats_SALE_recent | 43 | 0.0865 | 0.0869 | 0.501 | 0.0133–0.2751 | 0.65 |
| Flats_RENT | 43 | 0.0651 | 0.0627 | 0.491 | 0.0206–0.2227 | 0.60 |
| Shops_SALE | 43 | 0.2661 | 0.1257 | 0.321 | 0.0126–0.9632 | 0.72 |
| Shops_RENT | 43 | 0.2446 | 0.1457 | 0.373 | 0.0082–0.8192 | 0.76 |
| Houses_SALE_total | 43 | 0.4924 | 0.4121 | 0.456 | 0.0154–1.7953 | 0.85 |
| Houses_RENT | 43 | 0.1656 | 0.0801 | 0.326 | 0.0083–0.7536 | 0.89 |
| Plots_SALE | 38 | 0.4985 | 0.4033 | 0.447 | 0.0469–2.0097 | 1.05 |

## 2. EB Log-Implied Yield (`IMPLIED_ECOLOGICAL_LOG_RATIO_NOT_PROPERTY_PAIRED`)
- **Aundh Shops Sanity:** raw=10.41% (n_sale=8, n_rent=5) → EB (pooled var)=5.43% (w=0.156), EB (locality var)=5.56% (w=0.193)
- **Pre-leased Shops Benchmark (n=63):** median=4.30%, mean=4.30%

| Asset | n_loc | Pooled-var τ | Pooled-var med EB % | Loc-var τ | Loc-var med EB % |
|---|---:|---:|---:|---:|---:|
| flats | 43 | 0.1078 | 3.43% | 0.1051 | 3.43% |
| shops | 43 | 0.1233 | 4.85% | 0.2042 | 4.85% |
| houses | 43 | 0.1359 | 2.77% | 0.2068 | 2.75% |

## 3. Macro Effective Sample Sizes (AR(1)-Adjusted)
> **Warning:** `sigma_yoy` is the SD of overlapping 4-quarter changes (NOT i.i.d. annual volatility). NHB indices are 4Q moving averages.

| Corridor | n_yoy | mu_yoy % | sigma_yoy % | AR(1) | n_eff_mean | n_eff_var | SE_AR | dlog_ann_sd % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nhb_pune | 27 | 4.06 | 2.86 | 0.860 | 2.03 | 4.04 | 0.0982 | 1.92 |
| nhb_pcmc | 27 | 2.35 | 2.96 | 0.922 | 1.09 | 2.19 | 0.0745 | 1.95 |
| nhb_chakan | 27 | 2.03 | 4.19 | 0.875 | 1.81 | 3.60 | 0.0933 | 2.80 |
| rbi_pune | 14 | 3.86 | 2.68 | 0.016 | 13.55 | 13.99 | 0.2672 | 4.33 |

## 4. Phase 1 Hardening (Student-t df ≤ 100 Cap & KS Effect Size)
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

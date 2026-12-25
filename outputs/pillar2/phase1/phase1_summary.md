# Pillar 2 — Phase 1: Hardened DGP Audit, Distribution Fitting & Empirical Bayes Priors

- **Generated (UTC):** `2026-12-25T09:40:18.457863+00:00`
- **RNG Seed:** `42` | **GoF Bootstrap:** `500` | **Paired CI Bootstrap:** `5000`
- **Packages:** `numpy=2.4.6`, `scipy=1.17.1`, `pandas=3.1.0`, `statsmodels=not_installed`, `matplotlib=3.11.2`

## Diagnostic Status Table
| Check | Status | Metric |
|---|---|---|
| MahaRERA pincode consistency before dedup | **PASS** | 40 unique pincodes from 43 locality rows |
| Distribution optimization convergence (all 7 segments x 5 families) | **PASS** | 7/7 segments converged cleanly |
| Student-t near-Normal boundary flag (df > 100) | **REPORT** | Shops_RENT, Houses_RENT |
| Beta-Binomial overdispersion ratio (MahaRERA lapsed share) | **REPORT** | dispersion=5.42, p=1.449e-25 |
| Locality-paired registered-to-asking ratio sample count | **PASS** | n_paired_localities=29 (threshold >= 25) |
| NHB YoY rebase boundary protection | **PASS** | 0 violations |
| Raw Corr(NHB Pune YoY, Repo) COVID confounding disclosure | **WARN** | r=0.795 (covid_regime_confounded=True; do NOT use as causal) |

## Module A — Price & Rent Distribution Fitting (Exact Raw-Scale Jacobian AIC/BIC)
Scope note: `DESCRIPTIVE_POOLED_IID_APPROX_CLUSTERED_DATA`. Pooled listings exhibit locality clustering (`ICC > 0`) and quota sampling; KS bootstrap p-values are descriptive only.

| Segment | n | Excl. Undated Reg. | Best AIC | Best BIC | Normal P(≤0) | t df (near-Normal?) | KS p (Lognorm, iid approx) | KS p (Gamma, iid approx) |
|---|---:|---:|---|---|---:|---|---:|---:|
| Flats_SALE_recent | 928 | 11 | Gamma | Gamma | 0.0075 | 11.85 (False) | 0.0100 | 0.0100 |
| Flats_RENT | 501 | 2 | Log_Student_t | Lognormal | 0.0035 | 15.82 (False) | 0.5010 | 0.0160 |
| Shops_SALE | 342 | 0 | Lognormal | Lognormal | 0.0677 | 40.18 (False) | 0.5289 | 0.2555 |
| Shops_RENT | 215 | 0 | Lognormal | Lognormal | 0.0605 | 518915361.48 (True) | 0.0958 | 0.0020 |
| Houses_SALE_total | 299 | 0 | Lognormal | Lognormal | 0.2361 | 14.85 (False) | 0.1557 | 0.0020 |
| Houses_RENT | 129 | 0 | Lognormal | Lognormal | 0.0283 | 334929385.52 (True) | 0.3713 | 0.3333 |
| Plots_SALE | 445 | 0 | Gamma | Gamma | 0.1093 | 22.67 (False) | 0.0020 | 0.0719 |

## Module B — MahaRERA Empirical Bayes Priors (40 Unique Pincodes)
- **Overdispersion test:** Pearson chi2=211.51, df=39, dispersion=5.42, p=1.449e-25
- **Beta-Binomial (Lapsed/Abeyance):** alpha=11.9903, beta=39.1497, prior_mean=0.2345, prior_effective_n=51.14, converged=True
- **Dirichlet-Multinomial (3-state):** alpha_completed=25.3936, alpha_ongoing=22.3172, alpha_lapsed=14.7100, converged=True
- **Pincode Delay Audit (`PINCODE` / `PINCODE_LEVEL_PRIOR_NOT_PROJECT_HAZARD`):** `pincode_zero_median_share=0.0250` (1/40 pincodes zero). Positive pincode medians: n=39, median=27.99 months.

## Module C — Locality-Paired Registered-to-Asking Ratio & Yield Shrinkage
- **Comparison unit:** `LOCALITY_MEDIANS_NOT_PROPERTY_PAIRED` (NOT property-level matched pairs)
- **Strict Recent (`exclude_undated_registered=True`):** n_pairs=29 (PASS), exp(mean)=0.7991 (95% CI: 0.7239–0.8782), exp(median)=0.8173
- **Sensitivity (`exclude_undated_registered=False`, +11 undated flat sale deeds):** n_pairs=29, exp(mean)=0.8152, exp(median)=0.8188
- **Yield shrinkage formula:** `w = min(sale_n, rent_n) / (min(sale_n, rent_n) + k); shrunk = w * local_yield_pct + (1 - w) * zone_median_yield_pct` (units: `%`).
- **Pre-leased shop benchmark (`11_shops_model_ready_ONLY.csv`):** n=63, median=4.298507462686567 %.

## Module D — Macro Corridor Volatility & Repo → SBI Pass-Through
- **Quarter range:** `2018-Q1 to 2026-Q3` | **Missing calendar quarters:** `[]`
- **Raw Corr(NHB Pune YoY, Repo):** `0.7950` (`covid_regime_confounded=True`, `do_not_use_raw_rate_hpi_corr_as_causal=True`)

| Series | Scope | n | Mean | SD | Min | Max | % Neg | AR(1) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| nhb_pune_hpi_assessment_yoy_pct | nhb_segment_id == 2 | 27 | 4.06 | 2.86 | -1.75 | 8.23 | 11.1% | 0.860 |
| nhb_pcmc_hpi_assessment_yoy_pct | nhb_segment_id == 2 | 27 | 2.35 | 2.96 | -1.94 | 6.61 | 29.6% | 0.922 |
| nhb_chakan_hpi_assessment_yoy_pct | nhb_segment_id == 2 | 27 | 2.03 | 4.19 | -7.62 | 8.17 | 29.6% | 0.875 |
| rbi_pune_hpi_yoy_pct | continuous_all_quarters | 14 | 3.86 | 2.68 | 0.23 | 10.97 | 0.0% | 0.016 |

### Repo → SBI Pass-Through Regressions (Newey-West HAC, maxlags=4)
| Specification | n | Slope(s) | HAC SE(s) | R² | Durbin-Watson |
|---|---:|---|---|---:|---:|
| levels_lag0 | 33 | repo_lag0=0.714 | 0.068 | 0.803 | 0.328 |
| levels_lag1 | 33 | repo_lag1=0.694 | 0.058 | 0.766 | 0.459 |
| levels_lag2 | 32 | repo_lag2=0.599 | 0.105 | 0.579 | 0.350 |
| first_diff_lag0_lag1 | 31 | d_repo_lag0=0.566, d_repo_lag1=0.238 | 0.155, 0.124 | 0.663 | 2.384 |

## Phase 2–3 Contracts & Limitations
- `pincode_zero_median_share` is a **pincode-level** summary statistic and must NOT be used as an individual project zero-delay probability.
- `locality_paired_registered_to_asking_ratio` compares **locality medians**, not property-level matched pairs.
- `effective_sample_size_proxy = min(sale_n, rent_n)` is a shrinkage proxy; refine with joint rent+sale variance in later phases.
- Pooled listing GoF KS bootstrap p-values assume i.i.d. observations and ignore locality clustering (`ICC > 0`).
- Raw macro correlation between NHB YoY and Repo is COVID-regime confounded and must not be interpreted causally.

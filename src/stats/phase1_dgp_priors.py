from __future__ import annotations

import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, special, stats

from src.stats.data_loader_v2 import (
    compute_dataset_fingerprints,
    deduplicate_maharera_by_pincode,
    load_asset_model_ready,
    load_locality_features_safe,
    load_macro_quarterly,
    load_market_summary_reference,
    validate_phase1_inputs,
)

GOF_INFERENCE_SCOPE = "DESCRIPTIVE_POOLED_IID_APPROX_CLUSTERED_DATA"
DELAY_OBSERVATION_UNIT = "PINCODE"
DELAY_MODEL_SCOPE = "PINCODE_LEVEL_PRIOR_NOT_PROJECT_HAZARD"
COMPARISON_UNIT = "LOCALITY_MEDIANS_NOT_PROPERTY_PAIRED"


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {"python": sys.version.split()[0], "platform": platform.platform()}
    for pkg in ("numpy", "scipy", "pandas", "statsmodels", "matplotlib"):
        try:
            mod = __import__(pkg)
            versions[pkg] = str(getattr(mod, "__version__", "unknown"))
        except ImportError:
            versions[pkg] = "not_installed"
    return versions


def _gamma_mle_zero_loc(x: np.ndarray) -> tuple[float, float, bool]:
    """Exact MLE for Gamma(shape=a, loc=0, scale=theta) via digamma/trigamma Newton."""
    mean_x = float(np.mean(x))
    log_mean = math.log(max(mean_x, 1e-300))
    mean_log = float(np.mean(np.log(x)))
    s = log_mean - mean_log
    if not np.isfinite(s) or s <= 1e-12:
        return float("nan"), float("nan"), False

    # Thom (1958) / Choi-Wette initial shape estimate
    a = (3.0 - s + math.sqrt((s - 3.0) ** 2 + 24.0 * s)) / (12.0 * s)
    converged = False
    for _ in range(30):
        if a <= 1e-6 or not np.isfinite(a):
            break
        f_val = math.log(a) - float(special.digamma(a)) - s
        f_prime = (1.0 / a) - float(special.polygamma(1, a))
        if abs(f_prime) < 1e-15:
            break
        step = f_val / f_prime
        a_new = max(1e-6, a - step)
        if abs(a_new - a) <= 1e-10 * max(1.0, a):
            a = a_new
            converged = True
            break
        a = a_new

    if not converged or not np.isfinite(a) or a <= 0.0:
        try:
            fit_a, _, fit_scale = stats.gamma.fit(x, floc=0.0)
            return float(fit_a), float(fit_scale), bool(np.isfinite(fit_a) and fit_a > 0 and np.isfinite(fit_scale) and fit_scale > 0)
        except Exception:
            return float("nan"), float("nan"), False
    scale = mean_x / a
    return float(a), float(scale), bool(np.isfinite(scale) and scale > 0.0)


def _fit_student_t_mle(lx: np.ndarray) -> tuple[float, float, float, bool]:
    """MLE for Student-t on log scale with finite convergence and parameter bounds checks."""
    try:
        df_t, loc_t, scale_t = stats.t.fit(lx)
        ok = bool(np.isfinite(df_t) and df_t > 0.0 and np.isfinite(loc_t) and np.isfinite(scale_t) and scale_t > 0.0)
        return float(df_t), float(loc_t), float(scale_t), ok
    except Exception:
        return float("nan"), float("nan"), float("nan"), False


def _fit_single_segment_distributions(
    segment_name: str,
    values: np.ndarray,
    n_excluded_undated_registered: int,
    rng: np.random.Generator,
    n_boot_gof: int,
) -> dict[str, Any]:
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x) & (x > 0.0)]
    n = int(x.shape[0])
    if n < 5:
        raise ValueError(f"Segment '{segment_name}' has too few positive observations ({n}) for distribution audit.")

    lx = np.log(x)

    raw_skew = float(stats.skew(x, bias=False))
    raw_kurt = float(stats.kurtosis(x, fisher=True, bias=False))
    log_skew = float(stats.skew(lx, bias=False))
    log_kurt = float(stats.kurtosis(lx, fisher=True, bias=False))

    shapiro_raw_x = x if n <= 5000 else rng.choice(x, size=5000, replace=False)
    shapiro_log_x = lx if n <= 5000 else np.log(shapiro_raw_x)
    shapiro_raw_p = float(stats.shapiro(shapiro_raw_x).pvalue)
    shapiro_log_p = float(stats.shapiro(shapiro_log_x).pvalue)

    # 1. Normal on raw INR scale (k=2)
    mu_raw = float(np.mean(x))
    sd_raw = float(np.std(x, ddof=0))
    norm_ok = bool(np.isfinite(mu_raw) and np.isfinite(sd_raw) and sd_raw > 0.0)
    ll_norm = float(np.sum(stats.norm.logpdf(x, loc=mu_raw, scale=sd_raw))) if norm_ok else float("-inf")
    normal_prob_nonpositive = float(stats.norm.cdf(0.0, loc=mu_raw, scale=sd_raw)) if norm_ok else float("nan")

    # 2. Gamma (floc=0) on raw INR scale (k=2)
    g_shape, g_scale, gamma_ok = _gamma_mle_zero_loc(x)
    ll_gamma = float(np.sum(stats.gamma.logpdf(x, a=g_shape, loc=0.0, scale=g_scale))) if gamma_ok else float("-inf")

    # Jacobian correction for log-scale densities onto raw INR scale: sum(logpdf(log x)) - sum(log x)
    sum_lx = float(np.sum(lx))

    # 3. Lognormal (k=2)
    mu_log = float(np.mean(lx))
    sd_log = float(np.std(lx, ddof=0))
    logn_ok = bool(np.isfinite(mu_log) and np.isfinite(sd_log) and sd_log > 0.0)
    ll_lognorm = float(np.sum(stats.norm.logpdf(lx, loc=mu_log, scale=sd_log)) - sum_lx) if logn_ok else float("-inf")

    # 4. Log-Student-t (k=3)
    t_df, t_loc, t_scale, t_ok = _fit_student_t_mle(lx)
    ll_log_t = float(np.sum(stats.t.logpdf(lx, df=t_df, loc=t_loc, scale=t_scale)) - sum_lx) if t_ok else float("-inf")
    student_t_near_normal_flag = bool(t_ok and t_df > 100.0)

    # 5. Log-Laplace (k=2)
    lap_loc = float(np.median(lx))
    lap_scale = float(np.mean(np.abs(lx - lap_loc)))
    lap_ok = bool(np.isfinite(lap_loc) and np.isfinite(lap_scale) and lap_scale > 0.0)
    ll_log_lap = float(np.sum(stats.laplace.logpdf(lx, loc=lap_loc, scale=lap_scale)) - sum_lx) if lap_ok else float("-inf")

    families = {
        "Normal": (ll_norm, 2, norm_ok),
        "Gamma": (ll_gamma, 2, gamma_ok),
        "Lognormal": (ll_lognorm, 2, logn_ok),
        "Log_Student_t": (ll_log_t, 3, t_ok),
        "Log_Laplace": (ll_log_lap, 2, lap_ok),
    }

    aic_map: dict[str, float] = {}
    bic_map: dict[str, float] = {}
    log_n = math.log(n)
    for fam, (ll_val, k_params, ok_flag) in families.items():
        if ok_flag and np.isfinite(ll_val):
            aic_map[fam] = 2.0 * k_params - 2.0 * ll_val
            bic_map[fam] = k_params * log_n - 2.0 * ll_val
        else:
            aic_map[fam] = float("inf")
            bic_map[fam] = float("inf")

    sorted_aic = sorted(aic_map.items(), key=lambda kv: kv[1])
    sorted_bic = sorted(bic_map.items(), key=lambda kv: kv[1])
    best_family_aic, best_aic = sorted_aic[0]
    best_family_bic, _ = sorted_bic[0]
    aic_second_best_gap = float(sorted_aic[1][1] - best_aic) if len(sorted_aic) > 1 and np.isfinite(sorted_aic[1][1]) else float("nan")
    delta_aic_normal_vs_best = float(aic_map["Normal"] - best_aic) if np.isfinite(aic_map["Normal"]) else float("nan")

    # Parametric bootstrap KS p-values on fixed reference candidates (no post-selection bias)
    ks_lognorm_obs = float(stats.kstest(lx, "norm", args=(mu_log, sd_log)).statistic) if logn_ok else float("nan")
    ks_gamma_obs = float(stats.kstest(x, "gamma", args=(g_shape, 0.0, g_scale)).statistic) if gamma_ok else float("nan")

    boot_ln_exceed = 0
    boot_gm_exceed = 0
    boot_gm_valid = 0
    if n_boot_gof > 0:
        if logn_ok:
            for _ in range(n_boot_gof):
                sim_lx = rng.normal(mu_log, sd_log, size=n)
                sim_mu = float(np.mean(sim_lx))
                sim_sd = float(np.std(sim_lx, ddof=0))
                if sim_sd > 0.0:
                    d_sim = float(stats.kstest(sim_lx, "norm", args=(sim_mu, sim_sd)).statistic)
                    if d_sim >= ks_lognorm_obs:
                        boot_ln_exceed += 1
        if gamma_ok:
            for _ in range(n_boot_gof):
                sim_x = rng.gamma(shape=g_shape, scale=g_scale, size=n)
                sim_a, sim_s, sim_ok = _gamma_mle_zero_loc(sim_x)
                if sim_ok:
                    boot_gm_valid += 1
                    d_sim = float(stats.kstest(sim_x, "gamma", args=(sim_a, 0.0, sim_s)).statistic)
                    if d_sim >= ks_gamma_obs:
                        boot_gm_exceed += 1

    boot_p_lognorm = float((boot_ln_exceed + 1) / (n_boot_gof + 1)) if (logn_ok and n_boot_gof > 0) else float("nan")
    boot_p_gamma = float((boot_gm_exceed + 1) / (boot_gm_valid + 1)) if (gamma_ok and boot_gm_valid > 0) else float("nan")

    return {
        "segment": segment_name,
        "n": n,
        "n_excluded_undated_registered": int(n_excluded_undated_registered),
        "raw_skew": raw_skew,
        "raw_kurtosis": raw_kurt,
        "log_skew": log_skew,
        "log_kurtosis": log_kurt,
        "shapiro_raw_p": shapiro_raw_p,
        "shapiro_log_p": shapiro_log_p,
        "normal_prob_nonpositive": normal_prob_nonpositive,
        "normal_mu": mu_raw,
        "normal_sd": sd_raw,
        "gamma_shape": g_shape,
        "gamma_scale": g_scale,
        "lognorm_mu": mu_log,
        "lognorm_sd": sd_log,
        "student_t_df": t_df,
        "student_t_loc": t_loc,
        "student_t_scale": t_scale,
        "student_t_near_normal_flag": student_t_near_normal_flag,
        "laplace_loc": lap_loc,
        "laplace_scale": lap_scale,
        "ll_normal": ll_norm,
        "ll_gamma": ll_gamma,
        "ll_lognormal": ll_lognorm,
        "ll_log_student_t": ll_log_t,
        "ll_log_laplace": ll_log_lap,
        "aic_normal": aic_map["Normal"],
        "aic_gamma": aic_map["Gamma"],
        "aic_lognormal": aic_map["Lognormal"],
        "aic_log_student_t": aic_map["Log_Student_t"],
        "aic_log_laplace": aic_map["Log_Laplace"],
        "bic_normal": bic_map["Normal"],
        "bic_gamma": bic_map["Gamma"],
        "bic_lognormal": bic_map["Lognormal"],
        "bic_log_student_t": bic_map["Log_Student_t"],
        "bic_log_laplace": bic_map["Log_Laplace"],
        "all_fits_converged": bool(norm_ok and gamma_ok and logn_ok and t_ok and lap_ok),
        "best_family_aic": best_family_aic,
        "best_family_bic": best_family_bic,
        "delta_aic_normal_vs_best": delta_aic_normal_vs_best,
        "aic_second_best_gap": aic_second_best_gap,
        "ks_stat_lognormal": ks_lognorm_obs,
        "ks_stat_gamma": ks_gamma_obs,
        "bootstrap_ks_p_iid_approx_lognormal": boot_p_lognorm,
        "bootstrap_ks_p_iid_approx_gamma": boot_p_gamma,
        "gof_inference_scope": GOF_INFERENCE_SCOPE,
    }


def _load_default_distribution_segments(
    data_dir: Optional[str | Path] = None,
) -> dict[str, tuple[np.ndarray, int]]:
    segments: dict[str, tuple[np.ndarray, int]] = {}

    def add_seg(name: str, asset: str, side: str, value_col: str, apply_recency: bool) -> None:
        if apply_recency:
            strict_df = load_asset_model_ready(asset, side=side, exclude_stale_deeds=True, exclude_undated_registered=True, data_dir=data_dir)
            sens_df = load_asset_model_ready(asset, side=side, exclude_stale_deeds=True, exclude_undated_registered=False, data_dir=data_dir)
            excl_undated = int(len(sens_df) - len(strict_df))
            segments[name] = (pd.to_numeric(strict_df[value_col], errors="coerce").to_numpy(), excl_undated)
        else:
            df = load_asset_model_ready(asset, side=side, exclude_stale_deeds=True, exclude_undated_registered=False, data_dir=data_dir)
            excl_undated = int((df["deed_recency_status"] == "UNDATED_REGISTERED_DEED").sum())
            segments[name] = (pd.to_numeric(df[value_col], errors="coerce").to_numpy(), excl_undated)

    add_seg("Flats_SALE_recent", "flats", "SALE", "target_price_per_sqft", apply_recency=True)
    add_seg("Flats_RENT", "flats", "RENT", "target_price_per_sqft", apply_recency=True)
    add_seg("Shops_SALE", "shops", "SALE", "target_price_per_sqft", apply_recency=False)
    add_seg("Shops_RENT", "shops", "RENT", "target_price_per_sqft", apply_recency=False)
    add_seg("Houses_SALE_total", "houses", "SALE", "price_inr", apply_recency=False)
    add_seg("Houses_RENT", "houses", "RENT", "target_price_per_sqft", apply_recency=False)
    add_seg("Plots_SALE", "plots", "SALE", "target_price_per_sqft", apply_recency=False)
    return segments


def audit_price_rent_distributions(
    segments: Optional[dict[str, tuple[np.ndarray, int]]] = None,
    data_dir: Optional[str | Path] = None,
    seed: int = 42,
    n_boot_gof: int = 500,
) -> pd.DataFrame:
    """
    Module A: Compares Normal, Gamma (floc=0), Lognormal, Log-Student-t, and Log-Laplace
    strictly on the raw INR scale using exact Jacobian log-likelihoods.
    """
    resolved_segments = segments if segments is not None else _load_default_distribution_segments(data_dir)
    rows: list[dict[str, Any]] = []
    for idx, (seg_name, (vals, excl_undated)) in enumerate(resolved_segments.items()):
        seg_rng = np.random.default_rng(seed + idx)
        rows.append(
            _fit_single_segment_distributions(
                segment_name=seg_name,
                values=vals,
                n_excluded_undated_registered=excl_undated,
                rng=seg_rng,
                n_boot_gof=n_boot_gof,
            )
        )
    return pd.DataFrame(rows)


def _fit_beta_binomial_mle(k: np.ndarray, n: np.ndarray) -> dict[str, Any]:
    """MLE for Beta-Binomial(alpha, beta) via log-parameterized L-BFGS-B."""
    def neg_ll(log_params: np.ndarray) -> float:
        a = math.exp(float(log_params[0]))
        b = math.exp(float(log_params[1]))
        ll = np.sum(
            special.gammaln(n + 1.0)
            - special.gammaln(k + 1.0)
            - special.gammaln(n - k + 1.0)
            + special.gammaln(k + a)
            + special.gammaln(n - k + b)
            - special.gammaln(n + a + b)
            + special.gammaln(a + b)
            - special.gammaln(a)
            - special.gammaln(b)
        )
        return float(-ll) if np.isfinite(ll) else 1e30

    p_hat = float(np.clip(np.sum(k) / max(1.0, np.sum(n)), 1e-4, 1.0 - 1e-4))
    starts = [
        [math.log(p_hat * 10.0), math.log((1.0 - p_hat) * 10.0)],
        [math.log(p_hat * 40.0), math.log((1.0 - p_hat) * 40.0)],
        [math.log(1.0), math.log(5.0)],
    ]
    best_res = None
    bounds = [(-6.0, 10.0), (-6.0, 10.0)]
    for start in starts:
        res = optimize.minimize(neg_ll, x0=np.array(start, dtype=np.float64), method="L-BFGS-B", bounds=bounds)
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    alpha_bb = math.exp(float(best_res.x[0]))
    beta_bb = math.exp(float(best_res.x[1]))
    return {
        "alpha_bb": float(alpha_bb),
        "beta_bb": float(beta_bb),
        "prior_mean": float(alpha_bb / (alpha_bb + beta_bb)),
        "prior_effective_n": float(alpha_bb + beta_bb),
        "log_likelihood": float(-best_res.fun),
        "converged": bool(best_res.success),
    }


def _fit_dirichlet_multinomial_mle(counts: np.ndarray) -> dict[str, Any]:
    """MLE for 3-state Dirichlet-Multinomial(alpha_completed, alpha_ongoing, alpha_lapsed)."""
    n_tot = np.sum(counts, axis=1)

    def neg_ll(log_alphas: np.ndarray) -> float:
        alphas = np.exp(log_alphas)
        alpha_sum = float(np.sum(alphas))
        ll = np.sum(
            special.gammaln(n_tot + 1.0)
            - np.sum(special.gammaln(counts + 1.0), axis=1)
            + special.gammaln(alpha_sum)
            - special.gammaln(n_tot + alpha_sum)
            + np.sum(special.gammaln(counts + alphas[None, :]) - special.gammaln(alphas[None, :]), axis=1)
        )
        return float(-ll) if np.isfinite(ll) else 1e30

    shares = np.clip(np.sum(counts, axis=0) / max(1.0, float(np.sum(counts))), 1e-4, 1.0)
    shares = shares / np.sum(shares)
    starts = [np.log(shares * 15.0), np.log(shares * 50.0), np.log(np.array([2.0, 2.0, 1.0]))]
    bounds = [(-6.0, 10.0)] * counts.shape[1]
    best_res = None
    for start in starts:
        res = optimize.minimize(neg_ll, x0=start, method="L-BFGS-B", bounds=bounds)
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    alphas = np.exp(best_res.x)
    return {
        "alpha_completed": float(alphas[0]),
        "alpha_ongoing": float(alphas[1]),
        "alpha_lapsed": float(alphas[2]),
        "alpha_sum": float(np.sum(alphas)),
        "log_likelihood": float(-best_res.fun),
        "converged": bool(best_res.success),
    }


def fit_maharera_bayesian_priors(loc_df: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    """
    Module B: Fits Empirical Bayes Beta-Binomial and Dirichlet-Multinomial priors strictly
    on deduplicated unique pincodes (40 for Pune), audits pincode-level delay distribution,
    and joins shrunk posteriors back to all localities on pincode.
    """
    dedup = deduplicate_maharera_by_pincode(loc_df)
    n_pincodes = int(len(dedup))

    k_lapsed = dedup["maharera_lapsed_or_abeyance_projects"].astype(np.float64).to_numpy()
    k_completed = dedup["maharera_completed_projects"].astype(np.float64).to_numpy()
    k_ongoing = dedup["maharera_ongoing_projects"].astype(np.float64).to_numpy()
    n_total = dedup["maharera_total_projects"].astype(np.float64).to_numpy()

    valid_bb = n_total > 0
    k_bb = k_lapsed[valid_bb]
    n_bb = n_total[valid_bb]

    p_bar = float(np.sum(k_bb) / max(1.0, np.sum(n_bb)))
    expected_var = n_bb * p_bar * (1.0 - p_bar)
    pearson_chi2 = float(np.sum(((k_bb - n_bb * p_bar) ** 2) / np.maximum(expected_var, 1e-12)))
    df_chi2 = max(1, int(len(n_bb) - 1))
    dispersion_ratio = float(pearson_chi2 / df_chi2)
    chi2_p_val = float(stats.chi2.sf(pearson_chi2, df=df_chi2))

    bb_fit = _fit_beta_binomial_mle(k_bb, n_bb)
    counts_3 = np.column_stack([k_completed, k_ongoing, k_lapsed])
    counts_3 = counts_3[np.sum(counts_3, axis=1) > 0]
    dm_fit = _fit_dirichlet_multinomial_mle(counts_3)

    # Pincode-level delay distribution audit
    delays = pd.to_numeric(dedup["median_reported_delay_months_for_simulation"], errors="coerce").dropna().to_numpy(dtype=np.float64)
    n_zero_pincodes = int(np.sum(delays == 0.0))
    pos_delays = delays[delays > 0.0]
    n_pos_pincodes = int(len(pos_delays))
    pincode_zero_median_share = float(n_zero_pincodes / max(1, len(delays)))

    pos_delay_summary: dict[str, Any] = {
        "delay_observation_unit": DELAY_OBSERVATION_UNIT,
        "delay_model_scope": DELAY_MODEL_SCOPE,
        "n_pincodes_evaluated": int(len(delays)),
        "n_zero_pincodes": n_zero_pincodes,
        "n_positive_pincodes": n_pos_pincodes,
        "pincode_zero_median_share": pincode_zero_median_share,
        "phase3_contract_note": (
            "Do NOT treat pincode_zero_median_share as an individual project's zero-delay probability."
        ),
    }
    if n_pos_pincodes >= 3:
        log_pos = np.log(pos_delays)
        log_mu = float(np.mean(log_pos))
        log_sd = float(np.std(log_pos, ddof=0))
        sum_lp = float(np.sum(log_pos))
        ll_logn = float(np.sum(stats.norm.logpdf(log_pos, loc=log_mu, scale=log_sd)) - sum_lp)
        g_shape, g_scale, g_ok = _gamma_mle_zero_loc(pos_delays)
        ll_gam = float(np.sum(stats.gamma.logpdf(pos_delays, a=g_shape, loc=0.0, scale=g_scale))) if g_ok else float("-inf")
        pos_delay_summary.update({
            "pos_median_months": float(np.median(pos_delays)),
            "log_mu": log_mu,
            "log_sd": log_sd,
            "lognormal_aic_raw_scale": float(4.0 - 2.0 * ll_logn),
            "gamma_shape": g_shape,
            "gamma_scale": g_scale,
            "gamma_aic_raw_scale": float(4.0 - 2.0 * ll_gam) if g_ok else None,
            "preferred_positive_delay_family_aic": "Lognormal" if ll_logn >= ll_gam else "Gamma",
        })

    # Compute shrunk posteriors per unique pincode and join back to all localities
    a_bb = bb_fit["alpha_bb"]
    b_bb = bb_fit["beta_bb"]
    post_a = a_bb + k_lapsed
    post_b = b_bb + np.maximum(0.0, n_total - k_lapsed)
    post_lapsed_mean = post_a / (post_a + post_b)
    post_lapsed_lo = stats.beta.ppf(0.025, post_a, post_b)
    post_lapsed_hi = stats.beta.ppf(0.975, post_a, post_b)

    dm_post_c = dm_fit["alpha_completed"] + k_completed
    dm_post_o = dm_fit["alpha_ongoing"] + k_ongoing
    dm_post_l = dm_fit["alpha_lapsed"] + k_lapsed
    dm_denom = dm_post_c + dm_post_o + dm_post_l

    pin_post = pd.DataFrame({
        "pincode": dedup["pincode"],
        "raw_lapsed_share": np.where(n_total > 0, k_lapsed / np.maximum(n_total, 1.0), np.nan),
        "posterior_lapsed_mean": post_lapsed_mean,
        "posterior_lapsed_ci_low_95": post_lapsed_lo,
        "posterior_lapsed_ci_high_95": post_lapsed_hi,
        "dirichlet_post_completed_share": dm_post_c / dm_denom,
        "dirichlet_post_ongoing_share": dm_post_o / dm_denom,
        "dirichlet_post_lapsed_share": dm_post_l / dm_denom,
        "shrinkage_weight_n_over_n_plus_prior": n_total / (n_total + bb_fit["prior_effective_n"]),
    })

    keep_cols = [
        "pincode",
        "locality_name",
        "pune_zone",
        "maharera_total_projects",
        "maharera_completed_projects",
        "maharera_ongoing_projects",
        "maharera_lapsed_or_abeyance_projects",
        "maharera_extended_projects_count",
        "median_reported_delay_months",
        "median_reported_delay_months_for_simulation",
    ]
    available_keep = [c for c in keep_cols if c in loc_df.columns]
    localities_out = loc_df[available_keep].merge(pin_post, on="pincode", how="left")

    priors = {
        "n_unique_pincodes": n_pincodes,
        "n_localities_joined": int(len(localities_out)),
        "overdispersion_test": {
            "pearson_chi2": pearson_chi2,
            "df": df_chi2,
            "dispersion_ratio": dispersion_ratio,
            "p_value": chi2_p_val,
            "pooled_lapsed_rate": p_bar,
        },
        "beta_binomial_lapsed": bb_fit,
        "dirichlet_multinomial_3state": dm_fit,
        "pincode_delay_distribution": pos_delay_summary,
    }
    return priors, localities_out


def compute_locality_paired_ratio(
    flats_sale_df: pd.DataFrame,
    seed: int = 42,
    n_boot_ci: int = 5000,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """
    Computes locality_paired_registered_to_asking_ratio comparing locality medians
    (NOT property-level matched pairs), bootstrapping over paired localities.
    """
    reg_df = flats_sale_df[flats_sale_df["observation_type"] == "REGISTERED_TRANSACTION"].copy()
    ask_df = flats_sale_df[flats_sale_df["observation_type"] == "VERIFIED_LISTING"].copy()

    reg_grp = (
        reg_df.assign(log_ppsf=np.log(pd.to_numeric(reg_df["target_price_per_sqft"], errors="coerce")))
        .dropna(subset=["log_ppsf"])
        .groupby(["pincode", "locality_name"], as_index=False)
        .agg(
            n_registered=("log_ppsf", "count"),
            median_reg_ppsf=("target_price_per_sqft", "median"),
            median_log_reg=("log_ppsf", "median"),
        )
    )
    ask_grp = (
        ask_df.assign(log_ppsf=np.log(pd.to_numeric(ask_df["target_price_per_sqft"], errors="coerce")))
        .dropna(subset=["log_ppsf"])
        .groupby(["pincode", "locality_name"], as_index=False)
        .agg(
            n_asking=("log_ppsf", "count"),
            median_ask_ppsf=("target_price_per_sqft", "median"),
            median_log_ask=("log_ppsf", "median"),
        )
    )

    paired = reg_grp.merge(ask_grp, on=["pincode", "locality_name"], how="inner").sort_values(["pincode", "locality_name"]).reset_index(drop=True)
    if paired.empty:
        return {
            "n_paired_localities": 0,
            "locality_paired_registered_to_asking_ratio_exp_mean": None,
            "locality_paired_registered_to_asking_ratio_exp_median": None,
            "comparison_unit": COMPARISON_UNIT,
            "reliability_status": "WARN",
        }, paired

    paired["log_diff_reg_minus_ask"] = paired["median_log_reg"] - paired["median_log_ask"]
    paired["locality_paired_registered_to_asking_ratio"] = np.exp(paired["log_diff_reg_minus_ask"])
    paired["implied_discount_pct"] = (1.0 - paired["locality_paired_registered_to_asking_ratio"]) * 100.0

    log_diffs = paired["log_diff_reg_minus_ask"].to_numpy(dtype=np.float64)
    n_pairs = int(len(log_diffs))
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n_pairs, size=(n_boot_ci, n_pairs))
    boot_samples = log_diffs[boot_idx]
    boot_exp_mean = np.exp(np.mean(boot_samples, axis=1))
    boot_exp_median = np.exp(np.median(boot_samples, axis=1))

    summary = {
        "n_paired_localities": n_pairs,
        "n_registered_rows_total": int(paired["n_registered"].sum()),
        "n_asking_rows_total": int(paired["n_asking"].sum()),
        "mean_log_diff": float(np.mean(log_diffs)),
        "median_log_diff": float(np.median(log_diffs)),
        "locality_paired_registered_to_asking_ratio_exp_mean": float(np.exp(np.mean(log_diffs))),
        "exp_mean_ci_low_95": float(np.quantile(boot_exp_mean, 0.025)),
        "exp_mean_ci_high_95": float(np.quantile(boot_exp_mean, 0.975)),
        "locality_paired_registered_to_asking_ratio_exp_median": float(np.exp(np.median(log_diffs))),
        "exp_median_ci_low_95": float(np.quantile(boot_exp_median, 0.025)),
        "exp_median_ci_high_95": float(np.quantile(boot_exp_median, 0.975)),
        "comparison_unit": COMPARISON_UNIT,
        "bootstrap_unit": "PAIRED_LOCALITIES",
        "bootstrap_iterations": int(n_boot_ci),
        "reliability_status": "PASS" if n_pairs >= 25 else "WARN",
    }
    return summary, paired


def compute_yield_shrinkage_sensitivity(
    market_summary_df: pd.DataFrame,
    k_grid: tuple[int, ...] = (5, 10, 15, 20),
) -> pd.DataFrame:
    """
    Computes Empirical-Bayes-style zone yield shrinkage across k_grid on Flats, Shops,
    and Houses using effective_sample_size_proxy = min(sale_n, rent_n).
    """
    rows: list[dict[str, Any]] = []
    for asset in ("flats", "shops", "houses"):
        y_col = f"{asset}_implied_gross_yield_pct"
        s_col = f"{asset}_sale_n"
        r_col = f"{asset}_rent_n"
        if not all(col in market_summary_df.columns for col in (y_col, s_col, r_col)):
            continue

        work = market_summary_df[["locality_name", "pincode", "pune_zone", s_col, r_col, y_col]].copy()
        work["local_yield_pct"] = pd.to_numeric(work[y_col], errors="coerce")
        work["sale_n"] = pd.to_numeric(work[s_col], errors="coerce").fillna(0.0)
        work["rent_n"] = pd.to_numeric(work[r_col], errors="coerce").fillna(0.0)
        work["effective_sample_size_proxy"] = np.minimum(work["sale_n"], work["rent_n"])

        zone_medians = work.groupby("pune_zone")["local_yield_pct"].median()
        global_median = float(work["local_yield_pct"].median()) if work["local_yield_pct"].notna().any() else float("nan")
        work["zone_median_yield_pct"] = work["pune_zone"].map(zone_medians).fillna(global_median)

        valid = work.dropna(subset=["local_yield_pct", "zone_median_yield_pct"])
        for k_val in k_grid:
            w = valid["effective_sample_size_proxy"] / (valid["effective_sample_size_proxy"] + float(k_val))
            shrunk = w * valid["local_yield_pct"] + (1.0 - w) * valid["zone_median_yield_pct"]
            for idx_row, (_, rec) in enumerate(valid.iterrows()):
                rows.append({
                    "asset": asset,
                    "pincode": rec["pincode"],
                    "locality_name": rec["locality_name"],
                    "pune_zone": rec["pune_zone"],
                    "k": int(k_val),
                    "sale_n": float(rec["sale_n"]),
                    "rent_n": float(rec["rent_n"]),
                    "effective_sample_size_proxy": float(rec["effective_sample_size_proxy"]),
                    "shrinkage_weight_w": float(w.iloc[idx_row]),
                    "local_yield_pct": float(rec["local_yield_pct"]),
                    "zone_median_yield_pct": float(rec["zone_median_yield_pct"]),
                    "shrunk_yield_pct": float(shrunk.iloc[idx_row]),
                    "unit": "pct",
                    "proxy_formula": "w = min(sale_n, rent_n) / (min(sale_n, rent_n) + k)",
                })
    return pd.DataFrame(rows)


def audit_ask_to_close_and_yield_shrinkage(
    data_dir: Optional[str | Path] = None,
    loc_df: Optional[pd.DataFrame] = None,
    market_summary_df: Optional[pd.DataFrame] = None,
    seed: int = 42,
    n_boot_ci: int = 5000,
    k_grid: tuple[int, ...] = (5, 10, 15, 20),
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Module C: Locality-paired ask-to-close ratio (strict vs sensitivity) + yield shrinkage."""
    flats_strict = load_asset_model_ready("flats", side="SALE", exclude_stale_deeds=True, exclude_undated_registered=True, data_dir=data_dir)
    flats_sens = load_asset_model_ready("flats", side="SALE", exclude_stale_deeds=True, exclude_undated_registered=False, data_dir=data_dir)
    n_undated_flat_sale = int(len(flats_sens) - len(flats_strict))

    strict_summary, paired_strict_df = compute_locality_paired_ratio(flats_strict, seed=seed, n_boot_ci=n_boot_ci)
    sens_summary, _ = compute_locality_paired_ratio(flats_sens, seed=seed + 100, n_boot_ci=n_boot_ci)

    ms_df = market_summary_df if market_summary_df is not None else load_market_summary_reference(data_dir)
    yield_df = compute_yield_shrinkage_sensitivity(ms_df, k_grid=k_grid)

    shops_df = load_asset_model_ready("shops", data_dir=data_dir)
    preleased_bench: dict[str, Any] = {"n": 0}
    if "gross_yield_pct_preleased" in shops_df.columns:
        gy = pd.to_numeric(shops_df["gross_yield_pct_preleased"], errors="coerce").dropna()
        if len(gy) > 0:
            preleased_bench = {
                "n": int(len(gy)),
                "median_pct": float(gy.median()),
                "mean_pct": float(gy.mean()),
                "p25_pct": float(gy.quantile(0.25)),
                "p75_pct": float(gy.quantile(0.75)),
            }

    yield_summary_by_asset_k: list[dict[str, Any]] = []
    if not yield_df.empty:
        for (asset, k_val), grp in yield_df.groupby(["asset", "k"]):
            yield_summary_by_asset_k.append({
                "asset": str(asset),
                "k": int(k_val),
                "n_localities": int(len(grp)),
                "median_local_yield_pct": float(grp["local_yield_pct"].median()),
                "median_shrunk_yield_pct": float(grp["shrunk_yield_pct"].median()),
                "max_abs_shrinkage_pp": float((grp["shrunk_yield_pct"] - grp["local_yield_pct"]).abs().max()),
                "mean_weight_w": float(grp["shrinkage_weight_w"].mean()),
            })

    summary = {
        "n_undated_registered_flat_sale_deeds": n_undated_flat_sale,
        "ask_to_close_strict_recent": strict_summary,
        "ask_to_close_sensitivity_incl_undated": sens_summary,
        "yield_shrinkage_formula": "w = min(sale_n, rent_n) / (min(sale_n, rent_n) + k); shrunk = w * local_yield_pct + (1 - w) * zone_median_yield_pct",
        "yield_shrinkage_unit": "pct",
        "yield_shrinkage_note": "effective_sample_size_proxy = min(sale_n, rent_n) is a proxy; future phases may refine it using joint rent+sale variance.",
        "yield_shrinkage_summary": yield_summary_by_asset_k,
        "shops_preleased_gross_yield_benchmark": preleased_bench,
    }
    return summary, paired_strict_df, yield_df


def _quarter_to_index(yq: str) -> int:
    year_s, q_s = str(yq).strip().split("-Q")
    return int(year_s) * 4 + (int(q_s) - 1)


def _index_to_quarter(idx: int) -> str:
    return f"{idx // 4}-Q{(idx % 4) + 1}"


def _ols_newey_west_hac(
    y: np.ndarray,
    x_cols: np.ndarray,
    feature_names: list[str],
    maxlags: int = 4,
) -> dict[str, Any]:
    """Exact OLS with Newey-West (1987) Bartlett-kernel HAC SEs and Durbin-Watson statistic."""
    n = int(y.shape[0])
    k = int(x_cols.shape[1])
    if n <= k:
        raise ValueError(f"Insufficient observations (n={n}) for OLS regression with k={k} parameters.")

    xtx = x_cols.T @ x_cols
    xtx_inv = np.linalg.pinv(xtx)
    beta = xtx_inv @ (x_cols.T @ y)
    resid = y - x_cols @ beta

    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else float("nan")
    dw = float(np.sum(np.diff(resid) ** 2) / ss_res) if (n > 1 and ss_res > 0.0) else float("nan")

    # Bartlett-kernel meat matrix Omega
    scores = x_cols * resid[:, None]
    omega = scores.T @ scores
    eff_lags = min(maxlags, n - 1)
    for lag in range(1, eff_lags + 1):
        weight = 1.0 - (lag / float(eff_lags + 1))
        gamma_lag = scores[lag:].T @ scores[:-lag]
        omega = omega + weight * (gamma_lag + gamma_lag.T)

    cov_hac = xtx_inv @ omega @ xtx_inv
    se_hac = np.sqrt(np.maximum(0.0, np.diag(cov_hac)))
    t_stats = np.where(se_hac > 0.0, beta / np.maximum(se_hac, 1e-18), float("nan"))
    df_resid = n - k
    p_vals = np.array([
        float(2.0 * stats.t.sf(abs(t_v), df=df_resid)) if np.isfinite(t_v) else float("nan")
        for t_v in t_stats
    ])

    coeffs = {
        name: {
            "coef": float(beta[i]),
            "hac_se": float(se_hac[i]),
            "t_stat": float(t_stats[i]),
            "p_value": float(p_vals[i]),
        }
        for i, name in enumerate(feature_names)
    }
    return {
        "n": n,
        "maxlags": eff_lags,
        "r2": r2,
        "residual_sd": float(np.std(resid, ddof=k)),
        "durbin_watson": dw,
        "coefficients": coeffs,
        "hac_implementation": "numpy_newey_west_bartlett_no_small_sample_adj",
    }


def _series_summary_stats(series: pd.Series, name: str) -> dict[str, Any]:
    s = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=np.float64)
    if len(s) == 0:
        return {"series": name, "n": 0}
    ar1 = float(np.corrcoef(s[:-1], s[1:])[0, 1]) if (len(s) >= 3 and np.std(s[:-1]) > 0 and np.std(s[1:]) > 0) else float("nan")
    return {
        "series": name,
        "n": int(len(s)),
        "mean": float(np.mean(s)),
        "sd": float(np.std(s, ddof=1)) if len(s) > 1 else 0.0,
        "min": float(np.min(s)),
        "max": float(np.max(s)),
        "pct_negative": float(np.mean(s < 0.0) * 100.0),
        "ar1_autocorr": ar1,
    }


def audit_macro_cycles_and_rates(macro_df: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    """
    Module D: Audits macro continuity, corridor YoY volatility strictly inside nhb_segment_id==2
    plus continuous RBI Pune HPI, and Repo->SBI pass-through (Lag 0/1/2 + First-Difference HAC).
    """
    df = macro_df.copy()
    df["q_idx"] = df["year_quarter"].map(_quarter_to_index)
    df = df.sort_values("q_idx").reset_index(drop=True)

    full_q_range = list(range(int(df["q_idx"].min()), int(df["q_idx"].max()) + 1))
    observed_q = set(int(v) for v in df["q_idx"].tolist())
    missing_calendar_quarters = [_index_to_quarter(q) for q in full_q_range if q not in observed_q]

    segment_ranges: dict[str, dict[str, Any]] = {}
    if "nhb_segment_id" in df.columns:
        for seg_id, grp in df.groupby("nhb_segment_id", sort=True):
            segment_ranges[str(int(seg_id))] = {
                "n": int(len(grp)),
                "start": str(grp["year_quarter"].iloc[0]),
                "end": str(grp["year_quarter"].iloc[-1]),
            }

    key_cols = [
        "nhb_pune_hpi_assessment_yoy_pct",
        "nhb_pcmc_hpi_assessment_yoy_pct",
        "nhb_chakan_hpi_assessment_yoy_pct",
        "rbi_pune_hpi_yoy_pct",
        "rbi_repo_rate_pct",
        "sbi_base_home_loan_rate_pct",
    ]
    missing_by_col = {
        col: df.loc[df[col].isna(), "year_quarter"].tolist()
        for col in key_cols
        if col in df.columns
    }

    # Verify NHB YoY never bridges across rebase segment transitions
    nhb_cross_seg_nonnull = 0
    if "nhb_segment_id" in df.columns:
        for col in ("nhb_pune_hpi_assessment_yoy_pct", "nhb_pcmc_hpi_assessment_yoy_pct", "nhb_chakan_hpi_assessment_yoy_pct"):
            if col in df.columns:
                seg_start = df["nhb_segment_id"] != df["nhb_segment_id"].shift(1)
                # First 4 quarters after any rebase cannot legally carry an intra-segment YoY
                for idx_start in df.index[seg_start]:
                    check_slice = df.loc[idx_start: idx_start + 3, col]
                    if idx_start > 0:
                        nhb_cross_seg_nonnull += int(check_slice.notna().sum())

    corridor_rows: list[dict[str, Any]] = []
    seg2 = df[df["nhb_segment_id"] == 2] if "nhb_segment_id" in df.columns else df
    for col in ("nhb_pune_hpi_assessment_yoy_pct", "nhb_pcmc_hpi_assessment_yoy_pct", "nhb_chakan_hpi_assessment_yoy_pct"):
        if col in seg2.columns:
            row_s = _series_summary_stats(seg2[col], col)
            row_s["scope"] = "nhb_segment_id == 2"
            corridor_rows.append(row_s)

    if "rbi_pune_hpi_yoy_pct" in df.columns:
        rbi_s = _series_summary_stats(df["rbi_pune_hpi_yoy_pct"], "rbi_pune_hpi_yoy_pct")
        rbi_s["scope"] = "continuous_all_quarters"
        corridor_rows.append(rbi_s)

    corridor_df = pd.DataFrame(corridor_rows)

    # Exact calendar-quarter indexed lookup so lags/differences NEVER cross missing quarters
    indexed = df.set_index("q_idx")
    repo_s = pd.to_numeric(indexed["rbi_repo_rate_pct"], errors="coerce")
    sbi_s = pd.to_numeric(indexed["sbi_base_home_loan_rate_pct"], errors="coerce")

    reg_df = pd.DataFrame({
        "q_idx": indexed.index,
        "year_quarter": indexed["year_quarter"].values,
        "sbi": sbi_s.values,
        "repo_lag0": repo_s.values,
        "repo_lag1": [repo_s.get(q - 1, np.nan) for q in indexed.index],
        "repo_lag2": [repo_s.get(q - 2, np.nan) for q in indexed.index],
        "d_sbi": [sbi_s.get(q, np.nan) - sbi_s.get(q - 1, np.nan) for q in indexed.index],
        "d_repo_lag0": [repo_s.get(q, np.nan) - repo_s.get(q - 1, np.nan) for q in indexed.index],
        "d_repo_lag1": [repo_s.get(q - 1, np.nan) - repo_s.get(q - 2, np.nan) for q in indexed.index],
    })

    passthrough: dict[str, Any] = {}
    for label, y_col, x_names in (
        ("levels_lag0", "sbi", ["repo_lag0"]),
        ("levels_lag1", "sbi", ["repo_lag1"]),
        ("levels_lag2", "sbi", ["repo_lag2"]),
        ("first_diff_lag0_lag1", "d_sbi", ["d_repo_lag0", "d_repo_lag1"]),
    ):
        sub = reg_df[[y_col, *x_names]].dropna()
        if len(sub) > len(x_names) + 2:
            y_vec = sub[y_col].to_numpy(dtype=np.float64)
            x_mat = np.column_stack([np.ones(len(sub)), *[sub[c].to_numpy(dtype=np.float64) for c in x_names]])
            passthrough[label] = _ols_newey_west_hac(y_vec, x_mat, ["intercept", *x_names], maxlags=4)
        else:
            passthrough[label] = {"n": int(len(sub)), "status": "insufficient_rows"}

    raw_corr = float("nan")
    if "nhb_pune_hpi_assessment_yoy_pct" in seg2.columns and "rbi_repo_rate_pct" in seg2.columns:
        pair = seg2[["nhb_pune_hpi_assessment_yoy_pct", "rbi_repo_rate_pct"]].dropna()
        if len(pair) >= 3:
            raw_corr = float(pair["nhb_pune_hpi_assessment_yoy_pct"].corr(pair["rbi_repo_rate_pct"]))

    summary = {
        "n_quarters": int(len(df)),
        "quarter_range": f"{df['year_quarter'].iloc[0]} to {df['year_quarter'].iloc[-1]}",
        "missing_calendar_quarters": missing_calendar_quarters,
        "nhb_segment_ranges": segment_ranges,
        "missing_quarters_by_col": missing_by_col,
        "nhb_cross_segment_nonnull_yoy_violations": int(nhb_cross_seg_nonnull),
        "repo_to_sbi_passthrough": passthrough,
        "raw_corr_nhb_pune_yoy_vs_repo": raw_corr,
        "covid_regime_confounded": True,
        "do_not_use_raw_rate_hpi_corr_as_causal": True,
    }
    return summary, corridor_df


def _plot_qq_grid(segments: dict[str, tuple[np.ndarray, int]], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.5))
    ax_list = axes.flatten()
    for idx, (seg_name, (vals, _)) in enumerate(segments.items()):
        ax = ax_list[idx]
        x = np.asarray(vals, dtype=np.float64)
        x = x[np.isfinite(x) & (x > 0.0)]
        lx = np.log(x)
        stats.probplot(lx, dist="norm", plot=ax)
        ax.set_title(f"{seg_name} (n={len(x)})", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Theoretical Normal Quantiles", fontsize=8)
        ax.set_ylabel("log(INR)", fontsize=8)
        ax.grid(alpha=0.25)
    for j in range(len(segments), len(ax_list)):
        ax_list[j].axis("off")
    fig.suptitle("Pillar 2 Phase 1 — Log-Scale Q-Q Diagnostics (7 Pune Asset x Side Segments)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_maharera_caterpillar(loc_post_df: pd.DataFrame, prior_mean: float, out_path: Path) -> None:
    plot_df = (
        loc_post_df.drop_duplicates(subset=["pincode"])
        .sort_values("posterior_lapsed_mean")
        .reset_index(drop=True)
    )
    y = np.arange(len(plot_df))
    fig, ax = plt.subplots(figsize=(9.5, 9.5))
    ax.errorbar(
        plot_df["posterior_lapsed_mean"] * 100.0,
        y,
        xerr=[
            (plot_df["posterior_lapsed_mean"] - plot_df["posterior_lapsed_ci_low_95"]) * 100.0,
            (plot_df["posterior_lapsed_ci_high_95"] - plot_df["posterior_lapsed_mean"]) * 100.0,
        ],
        fmt="o",
        color="#2563eb",
        ecolor="#93c5fd",
        elinewidth=1.2,
        markersize=4.5,
        label="Posterior Lapsed Share (95% CI)",
    )
    ax.scatter(
        plot_df["raw_lapsed_share"] * 100.0,
        y,
        color="#dc2626",
        alpha=0.6,
        s=18,
        marker="x",
        label="Raw Lapsed Share (k/n)",
    )
    ax.axvline(prior_mean * 100.0, color="#0f172a", linestyle="--", linewidth=1.2, label=f"Empirical Bayes Prior Mean ({prior_mean*100:.1f}%)")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r.pincode} ({r.locality_name})" for r in plot_df.itertuples()], fontsize=6.8)
    ax.set_xlabel("Lapsed / Abeyance Project Share (%)")
    ax.set_title("MahaRERA Beta-Binomial Empirical Bayes Shrinkage (40 Unique Pincodes)", fontsize=11.5, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_macro_corridors_and_passthrough(macro_df: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.5))
    df = macro_df.copy()
    df["dt"] = pd.to_datetime(df["quarter_start_date"])
    seg2 = df[df["nhb_segment_id"] == 2] if "nhb_segment_id" in df.columns else df

    for col, label, color in (
        ("nhb_pune_hpi_assessment_yoy_pct", "NHB Pune YoY (seg 2)", "#2563eb"),
        ("nhb_pcmc_hpi_assessment_yoy_pct", "NHB PCMC YoY (seg 2)", "#059669"),
        ("nhb_chakan_hpi_assessment_yoy_pct", "NHB Chakan YoY (seg 2)", "#d97706"),
    ):
        if col in seg2.columns:
            ax1.plot(seg2["dt"], seg2[col], marker="o", markersize=3, linewidth=1.5, label=label, color=color)
    if "rbi_pune_hpi_yoy_pct" in df.columns:
        ax1.plot(df["dt"], df["rbi_pune_hpi_yoy_pct"], marker="s", markersize=3.5, linewidth=1.8, linestyle="--", label="RBI Pune HPI YoY (continuous)", color="#7c3aed")
    ax1.axhline(0.0, color="#475569", linewidth=0.8)
    ax1.set_title("Pune Micro-Market HPI YoY (%) — Rebase-Protected Segments", fontsize=11, fontweight="bold")
    ax1.set_ylabel("YoY %")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.5, ncol=2)

    ax2.plot(df["dt"], df["rbi_repo_rate_pct"], marker="o", markersize=3, linewidth=1.6, label="RBI Repo Rate (%)", color="#0f172a")
    ax2.plot(df["dt"], df["sbi_base_home_loan_rate_pct"], marker="s", markersize=3, linewidth=1.6, label="SBI Base Home Loan Rate (%)", color="#dc2626")
    ax2.set_title("Monetary Policy Pass-Through: RBI Repo vs. SBI Home Loan Floor", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Rate (%)")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _build_diagnostics(
    input_validation: dict[str, Any],
    dist_df: pd.DataFrame,
    maharera_priors: dict[str, Any],
    ask_yield_summary: dict[str, Any],
    macro_summary: dict[str, Any],
) -> list[dict[str, Any]]:
    strict_ac = ask_yield_summary["ask_to_close_strict_recent"]
    return [
        {
            "check": "MahaRERA pincode consistency before dedup",
            "status": "PASS" if input_validation["maharera_pincode_consistency"] == "PASS" else "FAIL",
            "metric": f"{maharera_priors['n_unique_pincodes']} unique pincodes from {input_validation['locality_rows']} locality rows",
        },
        {
            "check": "Distribution optimization convergence (all 7 segments x 5 families)",
            "status": "PASS" if bool(dist_df["all_fits_converged"].all()) else "WARN",
            "metric": f"{int(dist_df['all_fits_converged'].sum())}/{len(dist_df)} segments converged cleanly",
        },
        {
            "check": "Student-t near-Normal boundary flag (df > 100)",
            "status": "REPORT",
            "metric": ", ".join(dist_df.loc[dist_df["student_t_near_normal_flag"], "segment"].tolist()) or "None",
        },
        {
            "check": "Beta-Binomial overdispersion ratio (MahaRERA lapsed share)",
            "status": "REPORT",
            "metric": f"dispersion={maharera_priors['overdispersion_test']['dispersion_ratio']:.2f}, p={maharera_priors['overdispersion_test']['p_value']:.3e}",
        },
        {
            "check": "Locality-paired registered-to-asking ratio sample count",
            "status": strict_ac["reliability_status"],
            "metric": f"n_paired_localities={strict_ac['n_paired_localities']} (threshold >= 25)",
        },
        {
            "check": "NHB YoY rebase boundary protection",
            "status": "PASS" if macro_summary["nhb_cross_segment_nonnull_yoy_violations"] == 0 else "WARN",
            "metric": f"{macro_summary['nhb_cross_segment_nonnull_yoy_violations']} violations",
        },
        {
            "check": "Raw Corr(NHB Pune YoY, Repo) COVID confounding disclosure",
            "status": "WARN",
            "metric": f"r={macro_summary['raw_corr_nhb_pune_yoy_vs_repo']:.3f} (covid_regime_confounded=True; do NOT use as causal)",
        },
    ]


def _render_summary_markdown(
    metadata: dict[str, Any],
    dist_df: pd.DataFrame,
    maharera_priors: dict[str, Any],
    ask_yield_summary: dict[str, Any],
    macro_summary: dict[str, Any],
    corridor_df: pd.DataFrame,
    diagnostics: list[dict[str, Any]],
) -> str:
    lines: list[str] = [
        "# Pillar 2 — Phase 1: Hardened DGP Audit, Distribution Fitting & Empirical Bayes Priors",
        "",
        f"- **Generated (UTC):** `{metadata['generated_at_utc']}`",
        f"- **RNG Seed:** `{metadata['seed']}` | **GoF Bootstrap:** `{metadata['n_boot_gof']}` | **Paired CI Bootstrap:** `{metadata['n_boot_ci']}`",
        f"- **Packages:** `numpy={metadata['packages']['numpy']}`, `scipy={metadata['packages']['scipy']}`, `pandas={metadata['packages']['pandas']}`, `statsmodels={metadata['packages']['statsmodels']}`, `matplotlib={metadata['packages']['matplotlib']}`",
        "",
        "## Diagnostic Status Table",
        "| Check | Status | Metric |",
        "|---|---|---|",
    ]
    for d in diagnostics:
        lines.append(f"| {d['check']} | **{d['status']}** | {d['metric']} |")

    lines.extend([
        "",
        "## Module A — Price & Rent Distribution Fitting (Exact Raw-Scale Jacobian AIC/BIC)",
        f"Scope note: `{GOF_INFERENCE_SCOPE}`. Pooled listings exhibit locality clustering (`ICC > 0`) and quota sampling; KS bootstrap p-values are descriptive only.",
        "",
        "| Segment | n | Excl. Undated Reg. | Best AIC | Best BIC | Normal P(≤0) | t df (near-Normal?) | KS p (Lognorm, iid approx) | KS p (Gamma, iid approx) |",
        "|---|---:|---:|---|---|---:|---|---:|---:|",
    ])
    for r in dist_df.itertuples():
        lines.append(
            f"| {r.segment} | {r.n} | {r.n_excluded_undated_registered} | {r.best_family_aic} | {r.best_family_bic} | "
            f"{r.normal_prob_nonpositive:.4f} | {r.student_t_df:.2f} ({r.student_t_near_normal_flag}) | "
            f"{r.bootstrap_ks_p_iid_approx_lognormal:.4f} | {r.bootstrap_ks_p_iid_approx_gamma:.4f} |"
        )

    bb = maharera_priors["beta_binomial_lapsed"]
    dm = maharera_priors["dirichlet_multinomial_3state"]
    od = maharera_priors["overdispersion_test"]
    dl = maharera_priors["pincode_delay_distribution"]
    lines.extend([
        "",
        "## Module B — MahaRERA Empirical Bayes Priors (40 Unique Pincodes)",
        f"- **Overdispersion test:** Pearson chi2={od['pearson_chi2']:.2f}, df={od['df']}, dispersion={od['dispersion_ratio']:.2f}, p={od['p_value']:.3e}",
        f"- **Beta-Binomial (Lapsed/Abeyance):** alpha={bb['alpha_bb']:.4f}, beta={bb['beta_bb']:.4f}, prior_mean={bb['prior_mean']:.4f}, prior_effective_n={bb['prior_effective_n']:.2f}, converged={bb['converged']}",
        f"- **Dirichlet-Multinomial (3-state):** alpha_completed={dm['alpha_completed']:.4f}, alpha_ongoing={dm['alpha_ongoing']:.4f}, alpha_lapsed={dm['alpha_lapsed']:.4f}, converged={dm['converged']}",
        f"- **Pincode Delay Audit (`{dl['delay_observation_unit']}` / `{dl['delay_model_scope']}`):** `pincode_zero_median_share={dl['pincode_zero_median_share']:.4f}` ({dl['n_zero_pincodes']}/{dl['n_pincodes_evaluated']} pincodes zero). Positive pincode medians: n={dl['n_positive_pincodes']}, median={dl.get('pos_median_months', 'N/A')} months.",
    ])

    ac_s = ask_yield_summary["ask_to_close_strict_recent"]
    ac_sens = ask_yield_summary["ask_to_close_sensitivity_incl_undated"]
    lines.extend([
        "",
        "## Module C — Locality-Paired Registered-to-Asking Ratio & Yield Shrinkage",
        f"- **Comparison unit:** `{ac_s['comparison_unit']}` (NOT property-level matched pairs)",
        f"- **Strict Recent (`exclude_undated_registered=True`):** n_pairs={ac_s['n_paired_localities']} ({ac_s['reliability_status']}), exp(mean)={ac_s['locality_paired_registered_to_asking_ratio_exp_mean']:.4f} (95% CI: {ac_s['exp_mean_ci_low_95']:.4f}–{ac_s['exp_mean_ci_high_95']:.4f}), exp(median)={ac_s['locality_paired_registered_to_asking_ratio_exp_median']:.4f}",
        f"- **Sensitivity (`exclude_undated_registered=False`, +{ask_yield_summary['n_undated_registered_flat_sale_deeds']} undated flat sale deeds):** n_pairs={ac_sens['n_paired_localities']}, exp(mean)={ac_sens['locality_paired_registered_to_asking_ratio_exp_mean']:.4f}, exp(median)={ac_sens['locality_paired_registered_to_asking_ratio_exp_median']:.4f}",
        f"- **Yield shrinkage formula:** `{ask_yield_summary['yield_shrinkage_formula']}` (units: `%`).",
        f"- **Pre-leased shop benchmark (`11_shops_model_ready_ONLY.csv`):** n={ask_yield_summary['shops_preleased_gross_yield_benchmark']['n']}, median={ask_yield_summary['shops_preleased_gross_yield_benchmark'].get('median_pct', 'N/A')} %.",
    ])

    pt = macro_summary["repo_to_sbi_passthrough"]
    lines.extend([
        "",
        "## Module D — Macro Corridor Volatility & Repo → SBI Pass-Through",
        f"- **Quarter range:** `{macro_summary['quarter_range']}` | **Missing calendar quarters:** `{macro_summary['missing_calendar_quarters']}`",
        f"- **Raw Corr(NHB Pune YoY, Repo):** `{macro_summary['raw_corr_nhb_pune_yoy_vs_repo']:.4f}` (`covid_regime_confounded=True`, `do_not_use_raw_rate_hpi_corr_as_causal=True`)",
        "",
        "| Series | Scope | n | Mean | SD | Min | Max | % Neg | AR(1) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in corridor_df.itertuples():
        lines.append(
            f"| {r.series} | {r.scope} | {r.n} | {r.mean:.2f} | {r.sd:.2f} | {r.min:.2f} | {r.max:.2f} | {r.pct_negative:.1f}% | {r.ar1_autocorr:.3f} |"
        )

    lines.extend([
        "",
        "### Repo → SBI Pass-Through Regressions (Newey-West HAC, maxlags=4)",
        "| Specification | n | Slope(s) | HAC SE(s) | R² | Durbin-Watson |",
        "|---|---:|---|---|---:|---:|",
    ])
    for spec_name, res in pt.items():
        if "coefficients" not in res:
            lines.append(f"| {spec_name} | {res['n']} | N/A | N/A | N/A | N/A |")
            continue
        slope_items = [(k, v) for k, v in res["coefficients"].items() if k != "intercept"]
        slopes_s = ", ".join(f"{k}={v['coef']:.3f}" for k, v in slope_items)
        ses_s = ", ".join(f"{v['hac_se']:.3f}" for _, v in slope_items)
        lines.append(f"| {spec_name} | {res['n']} | {slopes_s} | {ses_s} | {res['r2']:.3f} | {res['durbin_watson']:.3f} |")

    lines.extend([
        "",
        "## Phase 2–3 Contracts & Limitations",
        "- `pincode_zero_median_share` is a **pincode-level** summary statistic and must NOT be used as an individual project zero-delay probability.",
        "- `locality_paired_registered_to_asking_ratio` compares **locality medians**, not property-level matched pairs.",
        "- `effective_sample_size_proxy = min(sale_n, rent_n)` is a shrinkage proxy; refine with joint rent+sale variance in later phases.",
        "- Pooled listing GoF KS bootstrap p-values assume i.i.d. observations and ignore locality clustering (`ICC > 0`).",
        "- Raw macro correlation between NHB YoY and Repo is COVID-regime confounded and must not be interpreted causally.",
    ])
    return "\n".join(lines) + "\n"


def run_phase1_dgp_audit(
    data_dir: Optional[str | Path] = None,
    output_dir: str | Path = "outputs/pillar2/phase1",
    seed: int = 42,
    n_boot_gof: int = 500,
    n_boot_ci: int = 5000,
) -> dict[str, Any]:
    """Orchestrates Pillar 2 Phase 1 audit across Modules A–E and writes all outputs."""
    out_path = Path(output_dir)
    plots_dir = out_path / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    input_validation = validate_phase1_inputs(data_dir)
    fingerprints = compute_dataset_fingerprints(data_dir)
    loc_df = load_locality_features_safe(data_dir)
    market_summary_df = load_market_summary_reference(data_dir)
    macro_df = load_macro_quarterly(data_dir)
    segments = _load_default_distribution_segments(data_dir)

    dist_df = audit_price_rent_distributions(segments=segments, seed=seed, n_boot_gof=n_boot_gof)
    maharera_priors, maharera_post_df = fit_maharera_bayesian_priors(loc_df)
    ask_yield_summary, paired_df, yield_df = audit_ask_to_close_and_yield_shrinkage(
        data_dir=data_dir,
        loc_df=loc_df,
        market_summary_df=market_summary_df,
        seed=seed,
        n_boot_ci=n_boot_ci,
    )
    macro_summary, corridor_df = audit_macro_cycles_and_rates(macro_df)

    # Save CSV artifacts
    dist_df.to_csv(out_path / "01_distribution_gof_audit.csv", index=False)
    maharera_post_df.to_csv(out_path / "02_maharera_bayesian_posteriors.csv", index=False)
    paired_df.to_csv(out_path / "03_flats_ask_to_close_paired.csv", index=False)
    yield_df.to_csv(out_path / "04_yield_shrinkage_sensitivity.csv", index=False)
    corridor_df.to_csv(out_path / "05_macro_corridor_calibration.csv", index=False)

    # Diagnostic plots
    _plot_qq_grid(segments, plots_dir / "fig1_log_price_qq_grid.png")
    _plot_maharera_caterpillar(
        maharera_post_df,
        maharera_priors["beta_binomial_lapsed"]["prior_mean"],
        plots_dir / "fig2_maharera_shrinkage_caterpillar.png",
    )
    _plot_macro_corridors_and_passthrough(macro_df, plots_dir / "fig3_macro_corridors_and_passthrough.png")

    diagnostics = _build_diagnostics(input_validation, dist_df, maharera_priors, ask_yield_summary, macro_summary)
    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_dir": input_validation["dataset_dir"],
        "dataset_fingerprints_sha256": fingerprints,
        "packages": _package_versions(),
        "seed": int(seed),
        "n_boot_gof": int(n_boot_gof),
        "n_boot_ci": int(n_boot_ci),
    }
    payload = {
        "metadata": metadata,
        "priors": {
            "distribution_gof_scope": GOF_INFERENCE_SCOPE,
            "maharera": maharera_priors,
            "ask_to_close_and_yield": ask_yield_summary,
            "macro": macro_summary,
        },
        "diagnostics": diagnostics,
    }
    (out_path / "phase1_priors.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_path / "phase1_summary.md").write_text(
        _render_summary_markdown(metadata, dist_df, maharera_priors, ask_yield_summary, macro_summary, corridor_df, diagnostics),
        encoding="utf-8",
    )
    return payload

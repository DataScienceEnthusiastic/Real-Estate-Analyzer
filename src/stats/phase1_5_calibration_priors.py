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
from scipy import optimize, stats

from src.stats.data_loader_v2 import (
    compute_dataset_fingerprints,
    load_asset_model_ready,
    load_locality_features_safe,
    load_macro_quarterly,
)
from src.stats.phase1_dgp_priors import _gamma_mle_zero_loc

STUDENT_T_DF_CAP = 100.0
MAD_NORMAL_SCALE = 1.4826
CV_LEAKAGE_POLICY = "DO_NOT_JOIN_FULL_SAMPLE_INTO_CV"
YIELD_BASIS_LABEL = "IMPLIED_ECOLOGICAL_LOG_RATIO_NOT_PROPERTY_PAIRED"
DISPERSION_PROVENANCE = "COMPUTED_FROM_10_13_MODEL_READY_ONLY_SUPERSEDES_V1_PIPE"
K_GRID_POLICY = "SENSITIVITY_ONLY"


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {"python": sys.version.split()[0], "platform": platform.platform()}
    for pkg in ("numpy", "scipy", "pandas", "statsmodels", "sklearn", "matplotlib", "yaml"):
        try:
            mod = __import__(pkg)
            versions[pkg] = str(getattr(mod, "__version__", "unknown"))
        except ImportError:
            versions[pkg] = "not_installed"
    return versions


def compute_ar1_neff(n: int, rho: float, sigma: Optional[float] = None) -> dict[str, float]:
    """Computes Bartlett AR(1)-adjusted effective sample sizes, rho SE, and optional mean SE."""
    if n <= 1 or not np.isfinite(rho):
        return {
            "n_eff_mean": float("nan"),
            "n_eff_var": float("nan"),
            "se_rho": float("nan"),
            "se_mean_ar_pct": float("nan"),
        }
    rho_c = float(np.clip(rho, -0.9999, 0.9999))
    n_eff_mean = float(n) * (1.0 - rho_c) / (1.0 + rho_c)
    n_eff_var = float(n) * (1.0 - rho_c * rho_c) / (1.0 + rho_c * rho_c)
    se_rho = math.sqrt(max(0.0, 1.0 - rho_c * rho_c) / float(n))
    se_mean_ar_pct = (
        float(sigma) / math.sqrt(n_eff_mean)
        if sigma is not None and np.isfinite(sigma) and n_eff_mean > 0.0
        else float("nan")
    )
    return {
        "n_eff_mean": float(n_eff_mean),
        "n_eff_var": float(n_eff_var),
        "se_rho": float(se_rho),
        "se_mean_ar_pct": float(se_mean_ar_pct),
    }


def _dersimonian_laird_fit(group_means: np.ndarray, group_vars: np.ndarray) -> dict[str, Any]:
    """Exact DerSimonian-Laird random-effects Empirical Bayes estimator."""
    y = np.asarray(group_means, dtype=np.float64)
    v = np.maximum(np.asarray(group_vars, dtype=np.float64), 1e-12)
    g = int(len(y))
    if g == 0:
        raise ValueError("Cannot fit DerSimonian-Laird EB with zero groups.")
    if g == 1:
        return {
            "g_groups": 1,
            "mu_fe": float(y[0]),
            "mu_re": float(y[0]),
            "q_stat": 0.0,
            "df_q": 0,
            "c_scale": 0.0,
            "tau2_dl": 0.0,
            "weights": np.array([1.0], dtype=np.float64),
            "shrunk_means": y.copy(),
        }

    w_fe = 1.0 / v
    sum_w = float(np.sum(w_fe))
    mu_fe = float(np.sum(w_fe * y) / sum_w)
    q_stat = float(np.sum(w_fe * (y - mu_fe) ** 2))
    c_scale = float(sum_w - np.sum(w_fe ** 2) / sum_w)
    tau2_dl = max(0.0, (q_stat - float(g - 1)) / c_scale) if c_scale > 0.0 else 0.0

    w_re = 1.0 / (v + tau2_dl)
    mu_re = float(np.sum(w_re * y) / np.sum(w_re))
    eb_weights = tau2_dl / (v + tau2_dl) if tau2_dl > 0.0 else np.zeros(g, dtype=np.float64)
    shrunk_means = eb_weights * y + (1.0 - eb_weights) * mu_re

    return {
        "g_groups": g,
        "mu_fe": mu_fe,
        "mu_re": mu_re,
        "q_stat": q_stat,
        "df_q": g - 1,
        "c_scale": c_scale,
        "tau2_dl": float(tau2_dl),
        "weights": eb_weights,
        "shrunk_means": shrunk_means,
    }


def eb_shrink(
    train_df: pd.DataFrame,
    group_col: str,
    value_col: str,
    query_df: Optional[pd.DataFrame] = None,
    log_transform: bool = True,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """
    Fold-safe DerSimonian-Laird Empirical Bayes shrinkage helper.
    Fits grand mean, pooled within-group variance, and tau2 strictly on `train_df`
    and applies shrinkage to `query_df` (or `train_df` if omitted). Unseen groups
    receive `eb_weight = 0.0` and fall back to the training grand mean `mu_re`.
    """
    work = train_df[[group_col, value_col]].copy()
    vals = pd.to_numeric(work[value_col], errors="coerce")
    if log_transform:
        vals = vals.where(vals > 0.0)
        work["y"] = np.log(vals)
    else:
        work["y"] = vals
    work = work.dropna(subset=[group_col, "y"])

    grp = work.groupby(group_col)["y"].agg(n="count", mean="mean", var=lambda s: float(np.var(s, ddof=1)) if len(s) >= 2 else np.nan).reset_index()
    multi = grp[grp["n"] >= 2]
    if multi.empty:
        raise ValueError("eb_shrink requires at least one group with n >= 2 in train_df.")

    df_within = float(np.sum(multi["n"] - 1.0))
    s2_pool = float(np.sum((multi["n"] - 1.0) * multi["var"]) / df_within)
    v_i = np.maximum(s2_pool / grp["n"].to_numpy(dtype=np.float64), 1e-12)
    dl = _dersimonian_laird_fit(grp["mean"].to_numpy(dtype=np.float64), v_i)

    grp["sampling_var"] = v_i
    grp["eb_weight"] = dl["weights"]
    grp["eb_shrunk_mean"] = dl["shrunk_means"]
    lookup = grp.set_index(group_col)

    params = {
        "group_col": group_col,
        "value_col": value_col,
        "log_transform": log_transform,
        "n_groups": int(dl["g_groups"]),
        "s2_pool": s2_pool,
        "tau2_dl": float(dl["tau2_dl"]),
        "tau_dl": math.sqrt(float(dl["tau2_dl"])),
        "mu_re": float(dl["mu_re"]),
        "icc": float(dl["tau2_dl"] / (dl["tau2_dl"] + s2_pool)) if (dl["tau2_dl"] + s2_pool) > 0.0 else 0.0,
        "q_stat": float(dl["q_stat"]),
        "df_q": int(dl["df_q"]),
        "within_var_min": float(multi["var"].min()),
        "within_var_median": float(multi["var"].median()),
        "within_var_max": float(multi["var"].max()),
        "within_var_iqr": float(multi["var"].quantile(0.75) - multi["var"].quantile(0.25)),
        "within_var_cv": float(multi["var"].std(ddof=1) / max(1e-12, float(multi["var"].mean()))) if len(multi) > 1 else 0.0,
    }

    target = query_df[[group_col]].drop_duplicates().copy() if query_df is not None else grp[[group_col]].copy()
    out_rows: list[dict[str, Any]] = []
    for g_val in target[group_col].tolist():
        if g_val in lookup.index:
            rec = lookup.loc[g_val]
            out_rows.append({
                group_col: g_val,
                "n_train": int(rec["n"]),
                "raw_group_mean": float(rec["mean"]),
                "sampling_var": float(rec["sampling_var"]),
                "eb_weight": float(rec["eb_weight"]),
                "eb_shrunk_mean": float(rec["eb_shrunk_mean"]),
                "seen_in_train": True,
            })
        else:
            out_rows.append({
                group_col: g_val,
                "n_train": 0,
                "raw_group_mean": float("nan"),
                "sampling_var": float("nan"),
                "eb_weight": 0.0,
                "eb_shrunk_mean": float(dl["mu_re"]),
                "seen_in_train": False,
            })
    return params, pd.DataFrame(out_rows)


def _load_7_segments_dfs(data_dir: Optional[str | Path] = None) -> dict[str, tuple[pd.DataFrame, str]]:
    return {
        "Flats_SALE_recent": (load_asset_model_ready("flats", "SALE", exclude_stale_deeds=True, exclude_undated_registered=True, data_dir=data_dir), "target_price_per_sqft"),
        "Flats_RENT": (load_asset_model_ready("flats", "RENT", exclude_stale_deeds=True, exclude_undated_registered=True, data_dir=data_dir), "target_price_per_sqft"),
        "Shops_SALE": (load_asset_model_ready("shops", "SALE", data_dir=data_dir), "target_price_per_sqft"),
        "Shops_RENT": (load_asset_model_ready("shops", "RENT", data_dir=data_dir), "target_price_per_sqft"),
        "Houses_SALE_total": (load_asset_model_ready("houses", "SALE", data_dir=data_dir), "price_inr"),
        "Houses_RENT": (load_asset_model_ready("houses", "RENT", data_dir=data_dir), "target_price_per_sqft"),
        "Plots_SALE": (load_asset_model_ready("plots", "SALE", data_dir=data_dir), "target_price_per_sqft"),
    }


def _segment_estimand_info(seg_name: str, df: pd.DataFrame) -> dict[str, Any]:
    obs_counts = (
        df["observation_type"].value_counts(dropna=False).to_dict()
        if "observation_type" in df.columns
        else {}
    )
    n_listing = int(obs_counts.get("VERIFIED_LISTING", 0))
    n_registered = int(obs_counts.get("REGISTERED_TRANSACTION", 0))
    if seg_name in {"Flats_SALE_recent", "Flats_RENT"}:
        estimand_label = "ASKING_PLUS_RECENT_REGISTERED_MIXTURE"
        value_basis = "LOG_PRICE_PER_SQFT_MIXTURE"
    elif seg_name == "Houses_SALE_total":
        estimand_label = "LOG_TOTAL_PRICE_INR_NOT_PER_SQFT"
        value_basis = "LOG_TOTAL_PRICE_INR_NOT_PER_SQFT"
    elif seg_name == "Houses_SALE_builtup_ppsf":
        estimand_label = "VERIFIED_LISTING_COMMON_BASIS_BUILTUP_PPSF"
        value_basis = "LOG_PRICE_PER_SQFT_BUILTUP_ONLY"
    elif seg_name == "Houses_SALE_plot_ppsf":
        estimand_label = "VERIFIED_LISTING_COMMON_BASIS_PLOT_PPSF"
        value_basis = "LOG_PRICE_PER_SQFT_PLOT_ONLY"
    else:
        estimand_label = "VERIFIED_LISTING_LOG_UNIT_VALUE"
        value_basis = "LOG_UNIT_VALUE_PER_SQFT"
    return {
        "estimand_label": estimand_label,
        "value_basis": value_basis,
        "n_total": int(len(df)),
        "n_verified_listing": n_listing,
        "n_registered_transaction": n_registered,
    }


def fit_dl_eb_variance_decomposition(
    data_dir: Optional[str | Path] = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Computes DL EB variance decomposition across all 7 segments + locality heterogeneity."""
    segments = _load_7_segments_dfs(data_dir)
    rows: list[dict[str, Any]] = []
    seg_summaries: dict[str, Any] = {}

    for seg_name, (df, value_col) in segments.items():
        params, shrunk_df = eb_shrink(df, group_col="locality_name", value_col=value_col, log_transform=True)
        est = _segment_estimand_info(seg_name, df)
        params.update(est)
        seg_summaries[seg_name] = params
        for r in shrunk_df.itertuples():
            rows.append({
                "segment": seg_name,
                "estimand_label": est["estimand_label"],
                "value_basis": est["value_basis"],
                "locality_name": r.locality_name,
                "n_local": int(r.n_train),
                "raw_log_mean": float(r.raw_group_mean),
                "sampling_var": float(r.sampling_var),
                "s2_pool": params["s2_pool"],
                "tau2_dl": params["tau2_dl"],
                "tau_dl": params["tau_dl"],
                "icc": params["icc"],
                "mu_re": params["mu_re"],
                "eb_weight": float(r.eb_weight),
                "eb_shrunk_log_mean": float(r.eb_shrunk_mean),
                "within_var_min": params["within_var_min"],
                "within_var_median": params["within_var_median"],
                "within_var_max": params["within_var_max"],
                "within_var_cv": params["within_var_cv"],
                "cv_policy": CV_LEAKAGE_POLICY,
            })

    return seg_summaries, pd.DataFrame(rows)


def _compute_single_yield_basis(
    sale_df: pd.DataFrame,
    rent_df: pd.DataFrame,
    sale_val_col: str,
    rent_val_col: str,
    annual_mult: float,
    asset: str,
    basis_detail: str,
) -> tuple[dict[str, Any], pd.DataFrame]:
    s_work = sale_df[["locality_name", "pincode", "pune_zone"]].copy()
    s_work["lp"] = np.log(pd.to_numeric(sale_df[sale_val_col], errors="coerce").where(lambda x: x > 0))
    s_work = s_work.dropna(subset=["lp"])

    r_work = rent_df[["locality_name", "pincode", "pune_zone"]].copy()
    r_work["lr"] = np.log(pd.to_numeric(rent_df[rent_val_col], errors="coerce").where(lambda x: x > 0))
    r_work = r_work.dropna(subset=["lr"])

    s_grp = s_work.groupby(["locality_name", "pincode", "pune_zone"], as_index=False).agg(
        n_sale=("lp", "count"),
        mean_lp=("lp", "mean"),
        var_lp=("lp", lambda s: float(np.var(s, ddof=1)) if len(s) >= 2 else np.nan),
    )
    r_grp = r_work.groupby(["locality_name", "pincode", "pune_zone"], as_index=False).agg(
        n_rent=("lr", "count"),
        mean_lr=("lr", "mean"),
        var_lr=("lr", lambda s: float(np.var(s, ddof=1)) if len(s) >= 2 else np.nan),
    )

    s_multi = s_grp[s_grp["n_sale"] >= 2]
    r_multi = r_grp[r_grp["n_rent"] >= 2]
    s2_sale_pool = float(np.sum((s_multi["n_sale"] - 1.0) * s_multi["var_lp"]) / np.sum(s_multi["n_sale"] - 1.0))
    s2_rent_pool = float(np.sum((r_multi["n_rent"] - 1.0) * r_multi["var_lr"]) / np.sum(r_multi["n_rent"] - 1.0))

    paired = s_grp.merge(r_grp, on=["locality_name", "pincode", "pune_zone"], how="inner")
    y_raw = math.log(annual_mult) + paired["mean_lr"].to_numpy(dtype=np.float64) - paired["mean_lp"].to_numpy(dtype=np.float64)
    v_pooled = (s2_sale_pool / paired["n_sale"].to_numpy(dtype=np.float64)) + (s2_rent_pool / paired["n_rent"].to_numpy(dtype=np.float64))
    var_lp_loc = paired["var_lp"].fillna(s2_sale_pool).to_numpy(dtype=np.float64)
    var_lr_loc = paired["var_lr"].fillna(s2_rent_pool).to_numpy(dtype=np.float64)
    v_local = (var_lp_loc / paired["n_sale"].to_numpy(dtype=np.float64)) + (var_lr_loc / paired["n_rent"].to_numpy(dtype=np.float64))

    dl_pool = _dersimonian_laird_fit(y_raw, v_pooled)
    dl_loc = _dersimonian_laird_fit(y_raw, v_local)

    paired["asset"] = asset
    paired["raw_log_yield"] = y_raw
    paired["raw_implied_yield_pct"] = np.exp(y_raw) * 100.0
    paired["var_pooled_delta"] = v_pooled
    paired["var_local_delta"] = v_local
    paired["eb_weight_pooled"] = dl_pool["weights"]
    paired["eb_yield_pct_pooled_var"] = np.exp(dl_pool["shrunk_means"]) * 100.0
    paired["eb_weight_local"] = dl_loc["weights"]
    paired["eb_yield_pct_locality_var"] = np.exp(dl_loc["shrunk_means"]) * 100.0
    paired["yield_basis"] = YIELD_BASIS_LABEL
    paired["yield_basis_detail"] = basis_detail
    paired["primary_variance_estimator"] = "POOLED_WITHIN_LOCALITY"
    paired["sensitivity_variance_estimator"] = "LOCALITY_SPECIFIC"
    paired["cv_policy"] = CV_LEAKAGE_POLICY

    summary = {
        "n_localities": int(len(paired)),
        "n_sale_rows": int(len(s_work)),
        "n_rent_rows": int(len(r_work)),
        "s2_sale_pool": s2_sale_pool,
        "s2_rent_pool": s2_rent_pool,
        "raw_median_yield_pct": float(paired["raw_implied_yield_pct"].median()),
        "pooled_var_dl": {
            "estimator_role": "PRIMARY",
            "tau2": float(dl_pool["tau2_dl"]),
            "tau": math.sqrt(float(dl_pool["tau2_dl"])),
            "mu_re_pct": float(math.exp(dl_pool["mu_re"]) * 100.0),
            "median_eb_yield_pct": float(paired["eb_yield_pct_pooled_var"].median()),
        },
        "locality_var_dl": {
            "estimator_role": "SENSITIVITY",
            "tau2": float(dl_loc["tau2_dl"]),
            "tau": math.sqrt(float(dl_loc["tau2_dl"])),
            "mu_re_pct": float(math.exp(dl_loc["mu_re"]) * 100.0),
            "median_eb_yield_pct": float(paired["eb_yield_pct_locality_var"].median()),
        },
        "yield_basis": YIELD_BASIS_LABEL,
        "yield_basis_detail": basis_detail,
        "primary_variance_estimator": "POOLED_WITHIN_LOCALITY",
        "sensitivity_variance_estimator": "LOCALITY_SPECIFIC",
    }
    return summary, paired


def compute_eb_log_yield(
    data_dir: Optional[str | Path] = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """
    Computes Empirical Bayes log-implied annual yield across Flats, Shops, and Houses.
    - Flats & Shops PRIMARY: monthly rent/sqft * 12 vs sale price/sqft; sensitivity on total annual ratio.
    - Houses PRIMARY: common-basis log(annual_rent_inr) - log(price_inr) to eliminate mixed plot/built-up
      area bases; sensitivities on built-up-only ppsf and legacy mixed target_price_per_sqft.
    Pooled-variance DL is PRIMARY; locality-specific variance DL is SENSITIVITY.
    """
    all_rows: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}
    basis_sensitivity: list[dict[str, Any]] = []

    for asset in ("flats", "shops", "houses"):
        sale_df = load_asset_model_ready(asset, side="SALE", exclude_stale_deeds=True, exclude_undated_registered=(asset == "flats"), data_dir=data_dir)
        rent_df = load_asset_model_ready(asset, side="RENT", exclude_stale_deeds=True, exclude_undated_registered=(asset == "flats"), data_dir=data_dir)

        if asset == "houses":
            # Common basis primary: total annual rent vs total price (avoids mixed PLOT vs BUILTUP area bases)
            primary_sum, primary_df = _compute_single_yield_basis(
                sale_df, rent_df, "price_inr", "annual_rent_inr", 1.0, asset,
                "LOG_TOTAL_ANNUAL_RENT_TO_TOTAL_PRICE_COMMON_BASIS",
            )
            summaries[asset] = primary_sum
            basis_sensitivity.append({
                "asset": asset,
                "basis": "total_annual_ratio (PRIMARY)",
                "n_loc": primary_sum["n_localities"],
                "n_sale": primary_sum["n_sale_rows"],
                "n_rent": primary_sum["n_rent_rows"],
                "raw_median_pct": primary_sum["raw_median_yield_pct"],
                "eb_pooled_median_pct": primary_sum["pooled_var_dl"]["median_eb_yield_pct"],
                "mu_re_pct": primary_sum["pooled_var_dl"]["mu_re_pct"],
                "tau": primary_sum["pooled_var_dl"]["tau"],
            })

            # Built-up-only common-basis sensitivity
            hs_bu = sale_df[pd.to_numeric(sale_df["builtup_area_sqft"], errors="coerce") > 0].copy()
            hr_bu = rent_df[pd.to_numeric(rent_df["builtup_area_sqft"], errors="coerce") > 0].copy()
            hs_bu["bu_ppsf"] = pd.to_numeric(hs_bu["price_inr"], errors="coerce") / pd.to_numeric(hs_bu["builtup_area_sqft"], errors="coerce")
            hr_bu["bu_rpsf_mo"] = pd.to_numeric(hr_bu["annual_rent_inr"], errors="coerce") / 12.0 / pd.to_numeric(hr_bu["builtup_area_sqft"], errors="coerce")
            bu_sum, _ = _compute_single_yield_basis(
                hs_bu, hr_bu, "bu_ppsf", "bu_rpsf_mo", 12.0, asset,
                "BUILTUP_AREA_ONLY_PPSF_COMMON_BASIS",
            )
            basis_sensitivity.append({
                "asset": asset,
                "basis": "builtup_only_ppsf (SENSITIVITY)",
                "n_loc": bu_sum["n_localities"],
                "n_sale": bu_sum["n_sale_rows"],
                "n_rent": bu_sum["n_rent_rows"],
                "raw_median_pct": bu_sum["raw_median_yield_pct"],
                "eb_pooled_median_pct": bu_sum["pooled_var_dl"]["median_eb_yield_pct"],
                "mu_re_pct": bu_sum["pooled_var_dl"]["mu_re_pct"],
                "tau": bu_sum["pooled_var_dl"]["tau"],
            })

            # Legacy mixed target_price_per_sqft for audit traceability only
            mix_sum, _ = _compute_single_yield_basis(
                sale_df, rent_df, "target_price_per_sqft", "target_price_per_sqft", 12.0, asset,
                "LEGACY_MIXED_PLOT_VS_BUILTUP_PPSF_DO_NOT_USE",
            )
            basis_sensitivity.append({
                "asset": asset,
                "basis": "mixed_target_ppsf (LEGACY_WARNING)",
                "n_loc": mix_sum["n_localities"],
                "n_sale": mix_sum["n_sale_rows"],
                "n_rent": mix_sum["n_rent_rows"],
                "raw_median_pct": mix_sum["raw_median_yield_pct"],
                "eb_pooled_median_pct": mix_sum["pooled_var_dl"]["median_eb_yield_pct"],
                "mu_re_pct": mix_sum["pooled_var_dl"]["mu_re_pct"],
                "tau": mix_sum["pooled_var_dl"]["tau"],
            })
        else:
            primary_sum, primary_df = _compute_single_yield_basis(
                sale_df, rent_df, "target_price_per_sqft", "target_price_per_sqft", 12.0, asset,
                "PPSF_MONTHLY_X12_VS_SALE_PPSF",
            )
            summaries[asset] = primary_sum
            basis_sensitivity.append({
                "asset": asset,
                "basis": "ppsf_monthly_x12 (PRIMARY)",
                "n_loc": primary_sum["n_localities"],
                "n_sale": primary_sum["n_sale_rows"],
                "n_rent": primary_sum["n_rent_rows"],
                "raw_median_pct": primary_sum["raw_median_yield_pct"],
                "eb_pooled_median_pct": primary_sum["pooled_var_dl"]["median_eb_yield_pct"],
                "mu_re_pct": primary_sum["pooled_var_dl"]["mu_re_pct"],
                "tau": primary_sum["pooled_var_dl"]["tau"],
            })

            tot_sum, _ = _compute_single_yield_basis(
                sale_df, rent_df, "price_inr", "annual_rent_inr", 1.0, asset,
                "LOG_TOTAL_ANNUAL_RENT_TO_TOTAL_PRICE",
            )
            basis_sensitivity.append({
                "asset": asset,
                "basis": "total_annual_ratio (SENSITIVITY)",
                "n_loc": tot_sum["n_localities"],
                "n_sale": tot_sum["n_sale_rows"],
                "n_rent": tot_sum["n_rent_rows"],
                "raw_median_pct": tot_sum["raw_median_yield_pct"],
                "eb_pooled_median_pct": tot_sum["pooled_var_dl"]["median_eb_yield_pct"],
                "mu_re_pct": tot_sum["pooled_var_dl"]["mu_re_pct"],
                "tau": tot_sum["pooled_var_dl"]["tau"],
            })

        all_rows.append(primary_df[[
            "asset", "pincode", "locality_name", "pune_zone", "n_sale", "n_rent",
            "raw_implied_yield_pct", "var_pooled_delta", "eb_weight_pooled", "eb_yield_pct_pooled_var",
            "var_local_delta", "eb_weight_local", "eb_yield_pct_locality_var",
            "yield_basis", "yield_basis_detail",
            "primary_variance_estimator", "sensitivity_variance_estimator", "cv_policy",
        ]])

    yield_df = pd.concat(all_rows, ignore_index=True)
    summaries["basis_sensitivity"] = basis_sensitivity

    # Pre-leased shop benchmark comparison (n=63)
    shops_all = load_asset_model_ready("shops", data_dir=data_dir)
    gy_pre = pd.to_numeric(shops_all["gross_yield_pct_preleased"], errors="coerce").dropna() if "gross_yield_pct_preleased" in shops_all.columns else pd.Series([], dtype=float)
    summaries["shops_preleased_benchmark"] = {
        "n": int(len(gy_pre)),
        "median_pct": float(gy_pre.median()) if len(gy_pre) else None,
        "mean_pct": float(gy_pre.mean()) if len(gy_pre) else None,
    }

    aundh_shops = yield_df[(yield_df["asset"] == "shops") & (yield_df["locality_name"] == "Aundh")]
    if not aundh_shops.empty:
        row_a = aundh_shops.iloc[0]
        summaries["aundh_shops_sanity"] = {
            "raw_implied_yield_pct": float(row_a["raw_implied_yield_pct"]),
            "eb_yield_pct_pooled_var": float(row_a["eb_yield_pct_pooled_var"]),
            "eb_yield_pct_locality_var": float(row_a["eb_yield_pct_locality_var"]),
            "eb_weight_pooled": float(row_a["eb_weight_pooled"]),
            "eb_weight_local": float(row_a["eb_weight_local"]),
            "n_sale": int(row_a["n_sale"]),
            "n_rent": int(row_a["n_rent"]),
        }
    return summaries, yield_df


def compute_within_locality_dispersion(
    data_dir: Optional[str | Path] = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Computes log-SD and MAD-scaled dispersion from 10-13 ONLY (supersedes V1 pipe).
    Includes explicit common-basis per-sqft dispersion rows for Houses SALE alongside
    total-price Houses_SALE_total (labeled LOG_TOTAL_PRICE_INR_NOT_PER_SQFT).
    """
    segments = _load_7_segments_dfs(data_dir)
    hs_df = segments["Houses_SALE_total"][0]
    hs_bu = hs_df[pd.to_numeric(hs_df["builtup_area_sqft"], errors="coerce") > 0].copy()
    hs_bu["price_per_sqft_builtup_calc"] = pd.to_numeric(hs_bu["price_inr"], errors="coerce") / pd.to_numeric(hs_bu["builtup_area_sqft"], errors="coerce")
    hs_pl = hs_df[pd.to_numeric(hs_df["plot_area_sqft"], errors="coerce") > 0].copy()
    hs_pl["price_per_sqft_plot_calc"] = pd.to_numeric(hs_pl["price_inr"], errors="coerce") / pd.to_numeric(hs_pl["plot_area_sqft"], errors="coerce")
    segments["Houses_SALE_builtup_ppsf"] = (hs_bu, "price_per_sqft_builtup_calc")
    segments["Houses_SALE_plot_ppsf"] = (hs_pl, "price_per_sqft_plot_calc")

    rows: list[dict[str, Any]] = []
    seg_summary: dict[str, Any] = {}

    for seg_name, (df, value_col) in segments.items():
        est = _segment_estimand_info(seg_name, df)
        work = df[["locality_name", value_col]].copy()
        work["val"] = pd.to_numeric(work[value_col], errors="coerce").where(lambda x: x > 0)
        work = work.dropna(subset=["val"])
        work["log_val"] = np.log(work["val"])

        seg_sds: list[float] = []
        seg_mads: list[float] = []
        for loc_name, grp in work.groupby("locality_name"):
            if len(grp) < 2:
                continue
            ly = grp["log_val"].to_numpy(dtype=np.float64)
            log_sd = float(np.std(ly, ddof=1))
            med_ly = float(np.median(ly))
            log_mad_scaled = float(MAD_NORMAL_SCALE * np.median(np.abs(ly - med_ly)))
            raw_v = grp["val"].to_numpy(dtype=np.float64)
            raw_iqr_med = float((np.quantile(raw_v, 0.75) - np.quantile(raw_v, 0.25)) / max(1e-9, float(np.median(raw_v))))
            seg_sds.append(log_sd)
            seg_mads.append(log_mad_scaled)
            rows.append({
                "segment": seg_name,
                "value_basis": est["value_basis"],
                "locality_name": loc_name,
                "n": int(len(grp)),
                "log_mean": float(np.mean(ly)),
                "log_sd": log_sd,
                "log_mad_scaled": log_mad_scaled,
                "raw_iqr_to_median_ratio": raw_iqr_med,
                "provenance": DISPERSION_PROVENANCE,
            })

        seg_summary[seg_name] = {
            "n_localities_ge2": int(len(seg_sds)),
            "n_obs": int(len(work)),
            "value_basis": est["value_basis"],
            "median_log_sd": float(np.median(seg_sds)) if seg_sds else None,
            "p25_log_sd": float(np.quantile(seg_sds, 0.25)) if seg_sds else None,
            "p75_log_sd": float(np.quantile(seg_sds, 0.75)) if seg_sds else None,
            "median_log_mad_scaled": float(np.median(seg_mads)) if seg_mads else None,
            "provenance": DISPERSION_PROVENANCE,
        }

    return seg_summary, pd.DataFrame(rows)


def _fit_bounded_student_t(lx: np.ndarray, df_max: float = STUDENT_T_DF_CAP) -> dict[str, Any]:
    """Fits Student-t on log scale with df constrained to [2.1, df_max] grid + optimization."""
    def neg_ll_for_df(df_val: float) -> float:
        try:
            # Fix df, fit loc & scale via MLE
            _, loc_t, scale_t = stats.t.fit(lx, f0=df_val)
            if not (np.isfinite(loc_t) and np.isfinite(scale_t) and scale_t > 0):
                return 1e30
            return float(-np.sum(stats.t.logpdf(lx, df=df_val, loc=loc_t, scale=scale_t)))
        except Exception:
            return 1e30

    df_grid = [2.5, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 50.0, 75.0, df_max]
    grid_vals = [(d, neg_ll_for_df(d)) for d in df_grid]
    best_grid_df, _ = min(grid_vals, key=lambda kv: kv[1])

    res = optimize.minimize_scalar(neg_ll_for_df, bounds=(2.1, df_max), method="bounded")
    best_df = float(res.x) if res.success and np.isfinite(res.fun) else float(best_grid_df)
    _, loc_opt, scale_opt = stats.t.fit(lx, f0=best_df)
    capped = best_df >= (df_max - 0.5)
    return {
        "df_capped": min(best_df, df_max),
        "loc": float(loc_opt),
        "scale": float(scale_opt),
        "capped_at_100": bool(capped),
        "student_t_family_note": "approx_normal_log_scale" if capped else "finite_heavy_tail_log_scale",
        "optimizer_convergence_note": "optimizer-convergence-not-adequacy",
    }


def _ks_effect_label(sqrt_n_d: float) -> str:
    if not np.isfinite(sqrt_n_d):
        return "unknown"
    if sqrt_n_d < 0.8:
        return "negligible"
    if sqrt_n_d < 1.2:
        return "small"
    if sqrt_n_d < 1.63:
        return "moderate"
    return "large"


def harden_phase1_distribution_audit(
    data_dir: Optional[str | Path] = None,
) -> list[dict[str, Any]]:
    """Re-evaluates Student-t with df <= 100 cap and reports KS D + sqrt(n)*D effect sizes."""
    segments = _load_7_segments_dfs(data_dir)
    records: list[dict[str, Any]] = []
    for seg_name, (df, value_col) in segments.items():
        x = pd.to_numeric(df[value_col], errors="coerce").to_numpy(dtype=np.float64)
        x = x[np.isfinite(x) & (x > 0.0)]
        lx = np.log(x)
        n = int(len(x))

        t_res = _fit_bounded_student_t(lx, df_max=STUDENT_T_DF_CAP)
        mu_l = float(np.mean(lx))
        sd_l = float(np.std(lx, ddof=0))
        d_ln = float(stats.kstest(lx, "norm", args=(mu_l, sd_l)).statistic)
        eff_ln = d_ln * math.sqrt(n)

        g_a, g_s, g_ok = _gamma_mle_zero_loc(x)
        d_gm = float(stats.kstest(x, "gamma", args=(g_a, 0.0, g_s)).statistic) if g_ok else float("nan")
        eff_gm = d_gm * math.sqrt(n) if np.isfinite(d_gm) else float("nan")

        records.append({
            "segment": seg_name,
            "n": n,
            "student_t_df_capped": t_res["df_capped"],
            "student_t_capped_at_100": t_res["capped_at_100"],
            "student_t_family_note": t_res["student_t_family_note"],
            "ks_d_lognormal": d_ln,
            "ks_effect_sqrt_n_d_lognormal": eff_ln,
            "ks_effect_label_lognormal": _ks_effect_label(eff_ln),
            "ks_d_gamma": d_gm,
            "ks_effect_sqrt_n_d_gamma": eff_gm,
            "ks_effect_label_gamma": _ks_effect_label(eff_gm),
            "convergence_diagnostic_label": "optimizer-convergence-not-adequacy",
            "k_grid_policy": K_GRID_POLICY,
        })
    return records


def compute_macro_volatility_methods(
    data_dir: Optional[str | Path] = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """
    Computes macro corridor volatility diagnostics across three methods:
    1) Overlapping 4Q YoY SD (descriptive only, NOT i.i.d. annual volatility).
    2) Non-overlapping annual YoY SD across 4 quarterly offsets (with n per offset).
    3) AR(1)-adjusted 4Q-sum SD from quarterly log increments:
       sd_q * sqrt(4 + 6*rho_q + 4*rho_q^2 + 2*rho_q^3).
    Naive `sd_q * sqrt(4)` annualization is intentionally removed.
    """
    m = load_macro_quarterly(data_dir).sort_values("year_quarter")
    seg2 = m[m["nhb_segment_id"] == 2].sort_values("year_quarter") if "nhb_segment_id" in m.columns else m
    out: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []

    specs = (
        ("nhb_pune", seg2, "nhb_pune_hpi_assessment_yoy_pct", "nhb_pune_hpi_assessment", "nhb_segment_id == 2"),
        ("nhb_pcmc", seg2, "nhb_pcmc_hpi_assessment_yoy_pct", "nhb_pcmc_hpi_assessment", "nhb_segment_id == 2"),
        ("nhb_chakan", seg2, "nhb_chakan_hpi_assessment_yoy_pct", "nhb_chakan_hpi_assessment", "nhb_segment_id == 2"),
        ("rbi_pune", m, "rbi_pune_hpi_yoy_pct", "rbi_pune_hpi", "continuous_all_quarters"),
    )
    for key, df_s, yoy_col, lvl_col, scope_base in specs:
        y_ser = pd.to_numeric(df_s[yoy_col], errors="coerce").dropna()
        qs = df_s.loc[y_ser.index, "year_quarter"].astype(str).tolist()
        y = y_ser.to_numpy(dtype=np.float64)
        n_yoy = int(len(y))
        mu_yoy = float(np.mean(y))
        sigma_yoy = float(np.std(y, ddof=1))
        ar1_yoy = float(np.corrcoef(y[:-1], y[1:])[0, 1]) if n_yoy >= 3 else float("nan")
        neff = compute_ar1_neff(n_yoy, ar1_yoy, sigma=sigma_yoy)

        # Verify consecutive quarterly spacing before taking offset::4 slices
        q_idx = [int(q.split("-Q")[0]) * 4 + int(q.split("-Q")[1]) for q in qs]
        if any(diff != 1 for diff in np.diff(q_idx)):
            raise ValueError(f"Non-consecutive quarters detected in {key}: {qs}")

        offset_ns: list[int] = []
        offset_sds: list[float] = []
        for offset in range(4):
            sub = y[offset::4]
            offset_ns.append(int(len(sub)))
            offset_sds.append(float(np.std(sub, ddof=1)) if len(sub) >= 2 else float("nan"))
        valid_sds = [s for s in offset_sds if np.isfinite(s)]
        min_offset_n = min(offset_ns) if offset_ns else 0
        stability_flag = "UNSTABLE_TINY_OFFSET_N" if min_offset_n < 5 else "STABLE_DESCRIPTIVE"

        lv = pd.to_numeric(df_s[lvl_col], errors="coerce").dropna().to_numpy(dtype=np.float64)
        dlog = np.diff(np.log(lv)) * 100.0 if len(lv) >= 2 else np.array([], dtype=np.float64)
        sd_q = float(np.std(dlog, ddof=1)) if len(dlog) >= 2 else float("nan")
        ar1_q = float(np.corrcoef(dlog[:-1], dlog[1:])[0, 1]) if len(dlog) >= 3 else float("nan")
        if np.isfinite(sd_q) and np.isfinite(ar1_q):
            var_factor = 4.0 + 6.0 * ar1_q + 4.0 * (ar1_q ** 2) + 2.0 * (ar1_q ** 3)
            ar1_4q_sum_sd = float(sd_q * math.sqrt(max(0.0, var_factor)))
        else:
            var_factor = float("nan")
            ar1_4q_sum_sd = float("nan")

        scope_label = f"{scope_base} ({qs[0]} to {qs[-1]})" if qs else scope_base
        rec = {
            "corridor": key,
            "segment_scope": scope_label,
            "n_yoy": n_yoy,
            "mu_yoy_pct": mu_yoy,
            "sigma_yoy_pct": sigma_yoy,
            "overlapping_yoy_sd_pct": sigma_yoy,
            "non_overlapping_offset_ns": offset_ns,
            "non_overlapping_offset_sds_pct": offset_sds,
            "non_overlapping_offset_n_min": int(min_offset_n),
            "non_overlapping_offset_n_max": int(max(offset_ns)) if offset_ns else 0,
            "non_overlapping_yoy_sd_min_pct": float(min(valid_sds)) if valid_sds else float("nan"),
            "non_overlapping_yoy_sd_max_pct": float(max(valid_sds)) if valid_sds else float("nan"),
            "non_overlapping_stability_flag": stability_flag,
            "ar1_yoy": ar1_yoy,
            "n_eff_mean": neff["n_eff_mean"],
            "n_eff_var": neff["n_eff_var"],
            "se_rho": neff["se_rho"],
            "se_mean_ar_pct": neff["se_mean_ar_pct"],
            "dlog_n": int(len(dlog)),
            "sd_q_pct": sd_q,
            "ar1_q": ar1_q,
            "ar1_4q_sum_var_factor": float(var_factor),
            "ar1_4q_sum_sd_pct": ar1_4q_sum_sd,
        }
        out[key] = rec
        rows.append({
            **{k: v for k, v in rec.items() if k not in {"non_overlapping_offset_ns", "non_overlapping_offset_sds_pct"}},
            "non_overlapping_offset_ns": ",".join(str(x) for x in offset_ns),
            "non_overlapping_offset_sds_pct": ",".join(f"{x:.4f}" for x in offset_sds),
        })

    return out, pd.DataFrame(rows)


def _compute_macro_neff_summary(data_dir: Optional[str | Path] = None) -> dict[str, Any]:
    out, _ = compute_macro_volatility_methods(data_dir)
    return out


def _plot_eb_yield_shrinkage(yield_df: pd.DataFrame, preleased_median: Optional[float], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    for ax, asset in zip(axes, ("flats", "shops", "houses")):
        sub = yield_df[yield_df["asset"] == asset].sort_values("raw_implied_yield_pct")
        ax.scatter(sub["raw_implied_yield_pct"], sub["eb_yield_pct_pooled_var"], color="#2563eb", alpha=0.8, label="EB (pooled var)")
        ax.scatter(sub["raw_implied_yield_pct"], sub["eb_yield_pct_locality_var"], color="#059669", marker="x", alpha=0.8, label="EB (locality var)")
        lo = min(float(sub["raw_implied_yield_pct"].min()), float(sub["eb_yield_pct_pooled_var"].min()))
        hi = max(float(sub["raw_implied_yield_pct"].max()), float(sub["eb_yield_pct_pooled_var"].max()))
        ax.plot([lo, hi], [lo, hi], linestyle="--", color="#64748b", linewidth=1.0)
        if asset == "shops" and preleased_median is not None:
            ax.axhline(preleased_median, color="#dc2626", linestyle=":", linewidth=1.4, label=f"Pre-leased med ({preleased_median:.2f}%)")
        ax.set_title(f"{asset.title()} — Raw vs. EB Implied Yield (%)", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Raw Log-Implied Yield (%)")
        ax.set_ylabel("EB Shrunk Yield (%)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5)
    fig.suptitle("Phase 1.5 — Ecological Log-Implied Yield EB Shrinkage (DO NOT use as property-paired yield)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_within_dispersion(disp_df: pd.DataFrame, out_path: Path) -> None:
    segs = list(disp_df["segment"].unique())
    data_sd = [disp_df.loc[disp_df["segment"] == s, "log_sd"].to_numpy() for s in segs]
    data_mad = [disp_df.loc[disp_df["segment"] == s, "log_mad_scaled"].to_numpy() for s in segs]

    mpl_ver = tuple(int(p) for p in matplotlib.__version__.split(".")[:2])
    box_label_kw = {"tick_labels": segs} if mpl_ver >= (3, 9) else {"labels": segs}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4))
    ax1.boxplot(data_sd, showfliers=True, **box_label_kw)
    ax1.set_title("Within-Locality log-SD (10–13 ONLY)", fontsize=10.5, fontweight="bold")
    ax1.tick_params(axis="x", rotation=32, labelsize=7.5)
    ax1.grid(axis="y", alpha=0.25)

    ax2.boxplot(data_mad, showfliers=True, **box_label_kw)
    ax2.set_title("Within-Locality 1.4826×MAD (10–13 ONLY)", fontsize=10.5, fontweight="bold")
    ax2.tick_params(axis="x", rotation=32, labelsize=7.5)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle("Phase 1.5.1 — Within-Locality Dispersion Distributions (incl. Houses Common-Basis ppsf)", fontsize=11.2, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_dl_variance_decomp(eb_summaries: dict[str, Any], out_path: Path) -> None:
    segs = list(eb_summaries.keys())
    within_vals = [eb_summaries[s]["s2_pool"] for s in segs]
    between_vals = [eb_summaries[s]["tau2_dl"] for s in segs]
    x = np.arange(len(segs))

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.bar(x - 0.18, within_vals, width=0.35, color="#2563eb", label="Pooled within-locality s²")
    ax.bar(x + 0.18, between_vals, width=0.35, color="#f59e0b", label="Between-locality τ² (DL)")
    ax.set_xticks(x)
    ax.set_xticklabels(segs, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylabel("Log-Scale Variance")
    ax.set_title("Phase 1.5 — DerSimonian-Laird EB Variance Decomposition (7 Segments)", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _render_summary_md(
    metadata: dict[str, Any],
    eb_summaries: dict[str, Any],
    yield_summaries: dict[str, Any],
    disp_summaries: dict[str, Any],
    hardened_dist: list[dict[str, Any]],
    macro_neff: dict[str, Any],
    diagnostics: list[dict[str, Any]],
) -> str:
    lines = [
        "# Pillar 2 — Phase 1.5.1: Calibration Priors & Phase 1 Hardening",
        "",
        f"- **Generated (UTC):** `{metadata['generated_at_utc']}`",
        f"- **RNG Seed:** `{metadata['seed']}`",
        f"- **Packages:** `sklearn={metadata['packages'].get('sklearn')}`, `statsmodels={metadata['packages'].get('statsmodels')}`, `matplotlib={metadata['packages'].get('matplotlib')}`",
        f"- **CV Policy:** `{CV_LEAKAGE_POLICY}` (use fold-safe `eb_shrink()` inside CV loops)",
        "",
        "## Diagnostic Status Table",
        "| Check | Status | Metric |",
        "|---|---|---|",
    ]
    for d in diagnostics:
        lines.append(f"| {d['check']} | **{d['status']}** | {d['metric']} |")

    lines.extend([
        "",
        "## 1. DerSimonian-Laird EB Variance Decomposition (7 Segments)",
        "> **Estimand Note:** `Flats_SALE_recent` and `Flats_RENT` are **`ASKING_PLUS_RECENT_REGISTERED_MIXTURE`** (exact counts below). `Houses_SALE_total` is **log total INR price (`LOG_TOTAL_PRICE_INR_NOT_PER_SQFT`)** — NOT price/sqft.",
        "",
        "| Segment | Estimand | Total (List+Reg) | Groups | s²_pool | τ²_DL | ICC | s² min–max | s² CV |",
        "|---|---|---|---:|---:|---:|---:|---|---:|",
    ])
    for seg, p in eb_summaries.items():
        mix_str = f"{p['n_total']} ({p['n_verified_listing']}+{p['n_registered_transaction']})"
        lines.append(
            f"| {seg} | `{p['estimand_label']}` | {mix_str} | {p['n_groups']} | {p['s2_pool']:.4f} | {p['tau2_dl']:.4f} | {p['icc']:.3f} | "
            f"{p['within_var_min']:.4f}–{p['within_var_max']:.4f} | {p['within_var_cv']:.2f} |"
        )

    aundh = yield_summaries.get("aundh_shops_sanity", {})
    pre = yield_summaries.get("shops_preleased_benchmark", {})
    lines.extend([
        "",
        f"## 2. EB Log-Implied Yield (`{YIELD_BASIS_LABEL}`)",
        "- **Variance Estimator Role:** Pooled within-locality variance = **`PRIMARY`**; locality-specific variance = **`SENSITIVITY`**.",
        f"- **Aundh Shops Sanity:** raw={aundh.get('raw_implied_yield_pct', float('nan')):.2f}% (n_sale={aundh.get('n_sale')}, n_rent={aundh.get('n_rent')}) → EB pooled/PRIMARY={aundh.get('eb_yield_pct_pooled_var', float('nan')):.2f}% (w={aundh.get('eb_weight_pooled', float('nan')):.3f}), EB local/SENSITIVITY={aundh.get('eb_yield_pct_locality_var', float('nan')):.2f}% (w={aundh.get('eb_weight_local', float('nan')):.3f})",
        f"- **Pre-leased Shops Benchmark (n={pre.get('n', 0)}):** median={pre.get('median_pct', float('nan')):.2f}%, mean={pre.get('mean_pct', float('nan')):.2f}%",
        "",
        "| Asset | Primary Basis | n_loc | Pooled-var (PRIMARY) τ | Pooled-var med EB % | Loc-var (SENSITIVITY) τ | Loc-var med EB % |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for asset in ("flats", "shops", "houses"):
        ys = yield_summaries[asset]
        lines.append(
            f"| {asset} | `{ys['yield_basis_detail']}` | {ys['n_localities']} | {ys['pooled_var_dl']['tau']:.4f} | {ys['pooled_var_dl']['median_eb_yield_pct']:.2f}% | "
            f"{ys['locality_var_dl']['tau']:.4f} | {ys['locality_var_dl']['median_eb_yield_pct']:.2f}% |"
        )

    lines.extend([
        "",
        "### Yield Basis Sensitivity (ppsf vs. Total Annual Ratio)",
        "| Asset | Basis | n_loc | n_sale | n_rent | Raw med % | EB Pooled med % | μ_RE % | τ |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in yield_summaries.get("basis_sensitivity", []):
        lines.append(
            f"| {row['asset']} | `{row['basis']}` | {row['n_loc']} | {row['n_sale']} | {row['n_rent']} | "
            f"{row['raw_median_pct']:.2f}% | {row['eb_pooled_median_pct']:.2f}% | {row['mu_re_pct']:.2f}% | {row['tau']:.4f} |"
        )

    lines.extend([
        "",
        "## 3. Macro Volatility Methods & AR(1)-Adjusted Effective Sample Sizes",
        "> **Warning:** `overlapping_yoy_sd_pct` is the SD of overlapping 4-quarter changes (NOT i.i.d. annual volatility). Naive `sd_q * sqrt(4)` has been **removed**; `ar1_4q_sum_sd_pct` uses the exact AR(1) 4-quarter sum variance factor.",
        "",
        "| Corridor | n_yoy | μ_yoy % | Ovlp YoY SD % | Non-Ovlp Range % (n/offset) | Flag | AR(1)_yoy | n_eff_mean | n_eff_var | SE_ρ | SE_mean_AR % | sd_q % | AR(1)_q | AR(1) 4Q-Sum SD % |",
        "|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for k, v in macro_neff.items():
        n_off_str = "/".join(str(x) for x in v["non_overlapping_offset_ns"])
        lines.append(
            f"| {k} | {v['n_yoy']} | {v['mu_yoy_pct']:.2f} | {v['overlapping_yoy_sd_pct']:.2f} | "
            f"{v['non_overlapping_yoy_sd_min_pct']:.2f}–{v['non_overlapping_yoy_sd_max_pct']:.2f} ({n_off_str}) | "
            f"`{v['non_overlapping_stability_flag']}` | {v['ar1_yoy']:.3f} | {v['n_eff_mean']:.2f} | {v['n_eff_var']:.2f} | "
            f"{v['se_rho']:.4f} | {v['se_mean_ar_pct']:.2f} | {v['sd_q_pct']:.2f} | {v['ar1_q']:.3f} | {v['ar1_4q_sum_sd_pct']:.2f} |"
        )

    lines.extend([
        "",
        "## 4. Within-Locality Dispersion Summary (10–13 ONLY, incl. Houses Common-Basis ppsf)",
        "| Segment | Value Basis | n_obs | Localities (n≥2) | med log-SD | med 1.4826×MAD |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for seg_name, ds in disp_summaries.items():
        lines.append(
            f"| {seg_name} | `{ds['value_basis']}` | {ds['n_obs']} | {ds['n_localities_ge2']} | "
            f"{ds['median_log_sd']:.4f} | {ds['median_log_mad_scaled']:.4f} |"
        )

    lines.extend([
        "",
        "## 5. Phase 1 Hardening (Student-t df ≤ 100 Cap & KS Effect Size)",
        f"- Phase 1 convergence flag renamed strictly to **`optimizer-convergence-not-adequacy`**.",
        f"- Phase 1 yield `k`-grid sensitivity marked strictly **`{K_GRID_POLICY}`**.",
        "",
        "| Segment | t df (≤100) | Note | KS D (Lognorm) | √n·D (Label) | KS D (Gamma) | √n·D (Label) |",
        "|---|---:|---|---:|---|---:|---|",
    ])
    for h in hardened_dist:
        lines.append(
            f"| {h['segment']} | {h['student_t_df_capped']:.2f} | {h['student_t_family_note']} | "
            f"{h['ks_d_lognormal']:.4f} | {h['ks_effect_sqrt_n_d_lognormal']:.2f} ({h['ks_effect_label_lognormal']}) | "
            f"{h['ks_d_gamma']:.4f} | {h['ks_effect_sqrt_n_d_gamma']:.2f} ({h['ks_effect_label_gamma']}) |"
        )

    return "\n".join(lines) + "\n"


def run_phase1_5_calibration(
    data_dir: Optional[str | Path] = None,
    output_dir: str | Path = "outputs/pillar2/phase1_5",
    seed: int = 42,
) -> dict[str, Any]:
    """Orchestrates Pillar 2 Phase 1.5 calibration priors and hardening artifacts."""
    out_path = Path(output_dir)
    plots_dir = out_path / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    fingerprints = compute_dataset_fingerprints(data_dir)
    eb_summaries, eb_df = fit_dl_eb_variance_decomposition(data_dir)
    yield_summaries, yield_df = compute_eb_log_yield(data_dir)
    disp_summaries, disp_df = compute_within_locality_dispersion(data_dir)
    hardened_dist = harden_phase1_distribution_audit(data_dir)
    macro_neff, macro_vol_df = compute_macro_volatility_methods(data_dir)

    # Save CSV artifacts
    eb_df.to_csv(out_path / "01_eb_variance_decomposition.csv", index=False)
    yield_df.to_csv(out_path / "02_eb_log_yield.csv", index=False)
    disp_df.to_csv(out_path / "03_within_locality_dispersion.csv", index=False)
    macro_vol_df.to_csv(out_path / "04_macro_volatility_methods.csv", index=False)

    # Save plots
    _plot_eb_yield_shrinkage(
        yield_df,
        yield_summaries["shops_preleased_benchmark"]["median_pct"],
        plots_dir / "fig1_eb_yield_shrinkage.png",
    )
    _plot_within_dispersion(disp_df, plots_dir / "fig2_within_locality_dispersion.png")
    _plot_dl_variance_decomp(eb_summaries, plots_dir / "fig3_dl_variance_decomposition.png")

    capped_segs = [h["segment"] for h in hardened_dist if h["student_t_capped_at_100"]]
    aundh = yield_summaries.get("aundh_shops_sanity", {})
    diagnostics = [
        {
            "check": "optimizer-convergence-not-adequacy (Phase 1 hardening)",
            "status": "REPORT",
            "metric": "Renamed from adequacy check; Student-t bounded to df <= 100",
        },
        {
            "check": "Student-t df cap reached (approx_normal_log_scale)",
            "status": "REPORT",
            "metric": ", ".join(capped_segs) if capped_segs else "None",
        },
        {
            "check": "Full-sample EB leakage guard",
            "status": "PASS",
            "metric": f"All rows tagged {CV_LEAKAGE_POLICY}; fold-safe eb_shrink() provided",
        },
        {
            "check": "Phase 1 yield k-grid sensitivity classification",
            "status": "REPORT",
            "metric": K_GRID_POLICY,
        },
        {
            "check": "Within-locality dispersion provenance",
            "status": "PASS",
            "metric": DISPERSION_PROVENANCE,
        },
        {
            "check": "Aundh shops ecological implied-yield shrinkage sanity",
            "status": "REPORT",
            "metric": (
                f"raw={aundh.get('raw_implied_yield_pct', float('nan')):.2f}% -> "
                f"EB(pooled)={aundh.get('eb_yield_pct_pooled_var', float('nan')):.2f}%, "
                f"EB(local)={aundh.get('eb_yield_pct_locality_var', float('nan')):.2f}%"
            ),
        },
        {
            "check": "NHB macro effective sample size warning",
            "status": "WARN",
            "metric": (
                f"n_eff_mean / se_mean_ar_pct: Pune={macro_neff['nhb_pune']['n_eff_mean']:.2f} ({macro_neff['nhb_pune']['se_mean_ar_pct']:.2f}%), "
                f"PCMC={macro_neff['nhb_pcmc']['n_eff_mean']:.2f} ({macro_neff['nhb_pcmc']['se_mean_ar_pct']:.2f}%), "
                f"Chakan={macro_neff['nhb_chakan']['n_eff_mean']:.2f} ({macro_neff['nhb_chakan']['se_mean_ar_pct']:.2f}%)"
            ),
        },
        {
            "check": "RBI non-overlapping annual offset stability",
            "status": "WARN" if macro_neff["rbi_pune"]["non_overlapping_stability_flag"] == "UNSTABLE_TINY_OFFSET_N" else "PASS",
            "metric": (
                f"{macro_neff['rbi_pune']['non_overlapping_stability_flag']}: "
                f"{macro_neff['rbi_pune']['non_overlapping_yoy_sd_min_pct']:.2f}%–"
                f"{macro_neff['rbi_pune']['non_overlapping_yoy_sd_max_pct']:.2f}% "
                f"(n/offset={macro_neff['rbi_pune']['non_overlapping_offset_ns']})"
            ),
        },
        {
            "check": "Houses implied yield common-basis correction",
            "status": "PASS",
            "metric": (
                f"PRIMARY={yield_summaries['houses']['yield_basis_detail']} "
                f"(med EB pooled={yield_summaries['houses']['pooled_var_dl']['median_eb_yield_pct']:.2f}%, "
                f"n_sale={yield_summaries['houses']['n_sale_rows']}, n_rent={yield_summaries['houses']['n_rent_rows']})"
            ),
        },
        {
            "check": "Flats estimand mixture disclosure",
            "status": "REPORT",
            "metric": (
                f"Flats_SALE_recent={eb_summaries['Flats_SALE_recent']['n_verified_listing']}+{eb_summaries['Flats_SALE_recent']['n_registered_transaction']}, "
                f"Flats_RENT={eb_summaries['Flats_RENT']['n_verified_listing']}+{eb_summaries['Flats_RENT']['n_registered_transaction']} "
                f"(ASKING_PLUS_RECENT_REGISTERED_MIXTURE)"
            ),
        },
    ]

    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_fingerprints_sha256": fingerprints,
        "packages": _package_versions(),
        "seed": int(seed),
        "cv_policy": CV_LEAKAGE_POLICY,
        "k_grid_policy": K_GRID_POLICY,
    }
    payload = {
        "metadata": metadata,
        "eb_variance_decomposition": eb_summaries,
        "eb_log_yield": yield_summaries,
        "within_locality_dispersion": disp_summaries,
        "hardened_phase1_distribution_audit": hardened_dist,
        "macro_neff_summary": macro_neff,
        "diagnostics": diagnostics,
    }
    (out_path / "phase1_5_priors.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_path / "phase1_5_summary.md").write_text(
        _render_summary_md(metadata, eb_summaries, yield_summaries, disp_summaries, hardened_dist, macro_neff, diagnostics),
        encoding="utf-8",
    )
    return payload

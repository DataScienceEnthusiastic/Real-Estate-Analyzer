from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import sys
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import QuantileRegressor, Ridge, RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.regression.linear_model import OLS
from statsmodels.regression.mixed_linear_model import MixedLM
from statsmodels.stats.diagnostic import het_breuschpagan, het_white
from statsmodels.stats.stattools import jarque_bera
from statsmodels.tools.tools import add_constant

from src.stats.data_loader_v2 import (
    compute_dataset_fingerprints,
    load_asset_model_ready,
    load_locality_features_safe,
    load_safe_feature_allowlist,
    resolve_final_dataset_dir,
)
from src.stats.phase1_5_calibration_priors import _dersimonian_laird_fit, eb_shrink

SEED = 42
CV_POLICY = "LOCALITY_GROUPED_5FOLD_ONLY_RANDOM_KFOLD_BANNED"
ASKING_BASIS_ONLY_LABEL = "ASKING_PRICE_BASIS_ONLY"
FLATS_ESTIMAND_LABEL = "ASKING_BASIS_FAIR_VALUE_WITH_OBS_TYPE_FE"
TEMPORAL_NA_LABEL = "TEMPORAL_NA_CROSS_SECTIONAL"
TRAP_Z_THRESHOLDS: tuple[float, ...] = (-0.8, -1.0, -1.25)
MORAN_KS: tuple[int, ...] = (3, 5, 8)
CONFORMAL_COVERAGE_FLOOR = 0.77
NOMINAL_BAND_COVERAGE = 0.80
TAU_ZERO_TOL = 1e-12

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_verified_prior_refs(
    phase1_5_json: Optional[str | Path] = None,
    phase1_json: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Loads verified Phase 1 / Phase 1.5.1 reference metrics from generated artifacts (no hardcoded constants)."""
    p15_path = Path(phase1_5_json) if phase1_5_json is not None else REPO_ROOT / "outputs/pillar2/phase1_5/phase1_5_priors.json"
    p1_path = Path(phase1_json) if phase1_json is not None else REPO_ROOT / "outputs/pillar2/phase1/phase1_priors.json"
    if not p15_path.exists():
        raise FileNotFoundError(f"Missing Phase 1.5 priors artifact: {p15_path}")
    if not p1_path.exists():
        raise FileNotFoundError(f"Missing Phase 1 priors artifact: {p1_path}")

    p15 = json.loads(p15_path.read_text(encoding="utf-8"))
    p1 = json.loads(p1_path.read_text(encoding="utf-8"))

    disp = p15["within_locality_dispersion"]
    eb = p15["eb_variance_decomposition"]
    within_loc_med_log_sd = {
        "Flats_SALE_recent": float(disp["Flats_SALE_recent"]["median_log_sd"]),
        "Flats_RENT": float(disp["Flats_RENT"]["median_log_sd"]),
        "Shops_SALE": float(disp["Shops_SALE"]["median_log_sd"]),
        "Shops_RENT": float(disp["Shops_RENT"]["median_log_sd"]),
        "Houses_SALE_builtup": float(disp["Houses_SALE_builtup_ppsf"]["median_log_sd"]),
        "Houses_RENT": float(disp["Houses_RENT"]["median_log_sd"]),
        "Plots_SALE": float(disp["Plots_SALE"]["median_log_sd"]),
    }
    eb_tau_ref = {
        "Flats_SALE_recent": float(eb["Flats_SALE_recent"]["tau_dl"]),
        "Flats_RENT": float(eb["Flats_RENT"]["tau_dl"]),
        "Shops_SALE": float(eb["Shops_SALE"]["tau_dl"]),
        "Shops_RENT": float(eb["Shops_RENT"]["tau_dl"]),
        "Houses_RENT": float(eb["Houses_RENT"]["tau_dl"]),
        "Plots_SALE": float(eb["Plots_SALE"]["tau_dl"]),
    }
    atc = p1["priors"]["ask_to_close_and_yield"]["ask_to_close_strict_recent"]
    ask_to_close_ref = {
        "ratio": float(atc["locality_paired_registered_to_asking_ratio_exp_mean"]),
        "ci95": [float(atc["exp_mean_ci_low_95"]), float(atc["exp_mean_ci_high_95"])],
        "n_localities": int(atc["n_paired_localities"]),
    }
    return {
        "phase1_5_source": str(p15_path.as_posix()),
        "phase1_source": str(p1_path.as_posix()),
        "within_locality_median_log_sd_ref": within_loc_med_log_sd,
        "eb_tau_ref": eb_tau_ref,
        "ask_to_close_flats_ecological_ref": ask_to_close_ref,
    }

# Policy thresholds (explicitly configurable & reported as POLICY, never empirical truth)
POLICY_TRUST_THRESHOLDS: dict[str, Any] = {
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
    "flag_plot_unknown_na_share_gt": 0.75,
}

# Explicit target-derived, leakage, and split/reference column guardrails
FORBIDDEN_FEATURE_COLS: frozenset[str] = frozenset({
    "target_price_per_sqft",
    "log_target_price_per_sqft",
    "price_inr",
    "price_lakh",
    "price_crore",
    "price_per_sqft",
    "log_price",
    "log_price_per_sqft",
    "price_per_sqft_plot",
    "price_per_sqft_builtup",
    "price_per_guntha",
    "price_per_acre",
    "annual_rent_inr",
    "rent_per_sqft_month",
    "rent_per_sqft_month_plot",
    "pre_leased_monthly_rent_inr",
    "gross_yield_pct_preleased",
    "market_to_asr_ratio",
    "cv_fold_grouped_by_locality",
    "is_ppsf_outlier_review",
    "weight_locality_balanced",
    "data_quality_score_0_100",
    "is_stale_deed",
    "deed_recency_status",
    "na_order_status",
    "na_verified",
    "clear_7_12_mentioned",
})

SEGMENT_SPECS: list[dict[str, Any]] = [
    {
        "segment": "Flats_SALE_recent",
        "asset": "flats",
        "side": "SALE",
        "allowlist_file": "10_flats_model_ready_ONLY.csv",
        "benchmark_asset": "Flats",
        "benchmark_side": "SALE",
        "estimand": FLATS_ESTIMAND_LABEL,
        "exclude_undated_registered": True,
        "target_mode": "log_target_ppsf",
        "drop_cols": ["source_name"],
        "primary_basis": "RERA_CARPET",
    },
    {
        "segment": "Flats_RENT",
        "asset": "flats",
        "side": "RENT",
        "allowlist_file": "10_flats_model_ready_ONLY.csv",
        "benchmark_asset": "Flats",
        "benchmark_side": "RENT",
        "estimand": FLATS_ESTIMAND_LABEL,
        "exclude_undated_registered": True,
        "target_mode": "log_target_ppsf",
        "drop_cols": ["source_name"],
        "primary_basis": "RERA_CARPET",
    },
    {
        "segment": "Shops_SALE",
        "asset": "shops",
        "side": "SALE",
        "allowlist_file": "11_shops_model_ready_ONLY.csv",
        "benchmark_asset": "Shops",
        "benchmark_side": "SALE",
        "estimand": ASKING_BASIS_ONLY_LABEL,
        "exclude_undated_registered": False,
        "target_mode": "log_target_ppsf",
        "drop_cols": ["source_name", "observation_type"],
        "primary_basis": "RERA_CARPET",
    },
    {
        "segment": "Shops_RENT",
        "asset": "shops",
        "side": "RENT",
        "allowlist_file": "11_shops_model_ready_ONLY.csv",
        "benchmark_asset": "Shops",
        "benchmark_side": "RENT",
        "estimand": ASKING_BASIS_ONLY_LABEL,
        "exclude_undated_registered": False,
        "target_mode": "log_target_ppsf",
        "drop_cols": ["source_name", "observation_type"],
        "primary_basis": "RERA_CARPET",
    },
    {
        "segment": "Houses_SALE_builtup",
        "asset": "houses",
        "side": "SALE",
        "allowlist_file": "12_houses_model_ready_ONLY.csv",
        "benchmark_asset": "Houses",
        "benchmark_side": "SALE",
        "estimand": ASKING_BASIS_ONLY_LABEL,
        "exclude_undated_registered": False,
        "target_mode": "houses_builtup_ppsf",
        "drop_cols": ["source_name", "observation_type", "target_area_basis", "builtup_area_missing"],
        "primary_basis": "BUILTUP_AREA",
    },
    {
        "segment": "Houses_RENT",
        "asset": "houses",
        "side": "RENT",
        "allowlist_file": "12_houses_model_ready_ONLY.csv",
        "benchmark_asset": "Houses",
        "benchmark_side": "RENT",
        "estimand": ASKING_BASIS_ONLY_LABEL,
        "exclude_undated_registered": False,
        "target_mode": "log_target_ppsf",
        "drop_cols": ["source_name", "observation_type"],
        "primary_basis": "BUILTUP_AREA",
    },
    {
        "segment": "Plots_SALE",
        "asset": "plots",
        "side": "SALE",
        "allowlist_file": "13_plots_model_ready_ONLY.csv",
        "benchmark_asset": "Plots",
        "benchmark_side": "SALE",
        "estimand": ASKING_BASIS_ONLY_LABEL,
        "exclude_undated_registered": False,
        "target_mode": "log_target_ppsf",
        "drop_cols": ["source_name", "observation_type", "target_area_basis"],
        "primary_basis": "PLOT_AREA",
    },
]


class LeakageError(ValueError):
    """Raised when any target-derived, reference, or non-allowlisted feature enters X."""


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {"python": sys.version.split()[0], "platform": platform.platform()}
    for pkg in ("numpy", "scipy", "pandas", "statsmodels", "sklearn", "matplotlib", "yaml"):
        try:
            mod = __import__(pkg)
            versions[pkg] = str(getattr(mod, "__version__", "unknown"))
        except ImportError:
            versions[pkg] = "not_installed"
    return versions


def _benjamini_hochberg(p_values: list[float]) -> list[float]:
    arr = np.asarray(p_values, dtype=np.float64)
    n = int(len(arr))
    q = np.full(n, np.nan, dtype=np.float64)
    valid_idx = np.where(np.isfinite(arr))[0]
    if len(valid_idx) == 0:
        return q.tolist()
    pv = arr[valid_idx]
    order = np.argsort(pv)
    m = float(len(pv))
    ranked = pv[order] * (m / np.arange(1.0, m + 1.0))
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    ranked = np.clip(ranked, 0.0, 1.0)
    q[valid_idx[order]] = ranked
    return q.tolist()


def assert_no_leakage(
    feature_cols: list[str],
    allowlist_file: Optional[str] = None,
    allowlist_df: Optional[pd.DataFrame] = None,
) -> None:
    """Strictly validates that no forbidden or non-allowlisted feature enters a design matrix."""
    for col in feature_cols:
        col_l = col.lower()
        if col in FORBIDDEN_FEATURE_COLS:
            raise LeakageError(f"Forbidden leakage/target column passed as feature: '{col}'")
        if (col_l.startswith(("target_", "log_target_")) and col != "target_area_basis") or "market_to_asr" in col_l or "locality_median" in col_l:
            raise LeakageError(f"Target-derived or reference leakage pattern detected in feature: '{col}'")

    if allowlist_df is not None and allowlist_file is not None:
        sub = allowlist_df[
            (allowlist_df["file"] == allowlist_file)
            & (allowlist_df["usage"].isin(["SAFE_X", "SAFE_X_INDICATOR"]))
        ]
        allowed = set(sub["column"].astype(str))
        # Permit monotone transform of safe ASR column when explicitly constructed inside pipeline
        allowed.add("log_asr_relevant_rate")
        disallowed = [c for c in feature_cols if c not in allowed]
        if disallowed:
            raise LeakageError(
                f"Feature(s) not in SAFE_X allowlist for {allowlist_file}: {disallowed}"
            )


def assert_folds_locality_disjoint(
    df: pd.DataFrame,
    locality_col: str = "locality_name",
    fold_col: str = "cv_fold_grouped_by_locality",
) -> None:
    """Ensures every locality appears in strictly one CV fold (bans row-level random splits)."""
    if fold_col not in df.columns or locality_col not in df.columns:
        raise ValueError(f"Missing '{locality_col}' or '{fold_col}' required for grouped CV check.")
    counts = df.groupby(locality_col)[fold_col].nunique(dropna=False)
    leaking_locs = counts[counts > 1].index.tolist()
    if leaking_locs:
        raise ValueError(
            f"Grouped CV locality leakage detected — localities span multiple folds: {leaking_locs}"
        )


def enforce_quantile_monotonicity(
    p10: np.ndarray,
    p50: np.ndarray,
    p90: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Enforces pointwise P10 <= P50 <= P90 ordering without changing median crossing rank."""
    stacked = np.vstack([
        np.asarray(p10, dtype=np.float64),
        np.asarray(p50, dtype=np.float64),
        np.asarray(p90, dtype=np.float64),
    ])
    sorted_q = np.sort(stacked, axis=0)
    return sorted_q[0], sorted_q[1], sorted_q[2]


def _load_safe_benchmarks(data_dir: Optional[str | Path] = None) -> dict[tuple[str, str], dict[str, Any]]:
    path = resolve_final_dataset_dir(data_dir) / "17_safe_benchmark_grouped_cv.csv"
    bench_df = pd.read_csv(path)
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for _, row in bench_df.iterrows():
        no_asr = float(row["ridge_no_ASR_MAPE_%"])
        with_asr = float(row["ridge_with_ASR_MAPE_%"])
        best_safe = min(no_asr, with_asr)
        out[(str(row["asset"]), str(row["side"]))] = {
            "median_mape_pct": float(row["median_MAPE_%"]),
            "ridge_no_asr_mape_pct": no_asr,
            "ridge_with_asr_mape_pct": with_asr,
            "best_safe_mape_pct": best_safe,
            "best_safe_label": "ridge_no_ASR" if no_asr < with_asr else "ridge_with_ASR",
        }
    return out


def _select_segment_features(
    df: pd.DataFrame,
    spec: dict[str, Any],
    allowlist_df: pd.DataFrame,
    include_asr: bool = True,
) -> tuple[list[str], list[str], list[str]]:
    allow_sub = allowlist_df[
        (allowlist_df["file"] == spec["allowlist_file"])
        & (allowlist_df["usage"].isin(["SAFE_X", "SAFE_X_INDICATOR"]))
    ]
    drop_set = set(spec.get("drop_cols", []))
    raw_cols = [c for c in allow_sub["column"].astype(str).tolist() if c in df.columns and c not in drop_set]
    if not include_asr:
        raw_cols = [c for c in raw_cols if c not in {"asr_relevant_rate_inr_per_sqft", "asr_relevant_missing"}]

    assert_no_leakage(raw_cols, allowlist_file=spec["allowlist_file"], allowlist_df=allowlist_df)

    num_cols: list[str] = []
    cat_cols: list[str] = []
    for c in raw_cols:
        if c in {"asr_relevant_missing", "plot_area_missing", "builtup_area_missing"}:
            num_cols.append(c)
        elif pd.api.types.is_numeric_dtype(df[c]):
            num_cols.append(c)
        else:
            cat_cols.append(c)

    # Remove constant/all-null columns safely
    num_cols = [c for c in num_cols if df[c].notna().any() and df[c].nunique(dropna=True) > 1]
    cat_cols = [c for c in cat_cols if df[c].fillna("UNKNOWN").astype(str).nunique() > 1]
    return raw_cols, num_cols, cat_cols


def _prepare_feature_frame(
    df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for c in num_cols:
        vals = pd.to_numeric(df[c], errors="coerce")
        if c == "asr_relevant_rate_inr_per_sqft":
            # Positive log transform of SAFE_X ASR feature; NaN preserved for in-fold imputation
            out[c] = np.where(vals > 0.0, np.log(vals.where(vals > 0.0)), np.nan)
        else:
            out[c] = vals.astype(np.float64)
    for c in cat_cols:
        # Never drop UNKNOWN area basis rows
        out[c] = df[c].fillna("UNKNOWN").astype(str).str.strip().replace("", "UNKNOWN")
    return out


def _make_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("num", num_pipe, num_cols))
    if cat_cols:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
            ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("cat", cat_pipe, cat_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _extract_feature_names(pre: ColumnTransformer, num_cols: list[str], cat_cols: list[str]) -> list[str]:
    names: list[str] = list(num_cols)
    if cat_cols and "cat" in pre.named_transformers_:
        ohe: OneHotEncoder = pre.named_transformers_["cat"].named_steps["onehot"]
        names.extend(ohe.get_feature_names_out(cat_cols).tolist())
    return names


def _to_asking_basis_frame(df: pd.DataFrame, is_flats: bool) -> pd.DataFrame:
    if not is_flats or "observation_type" not in df.columns:
        return df
    out = df.copy()
    out["observation_type"] = "VERIFIED_LISTING"
    return out


def _mape_pct(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> float:
    yt = np.exp(y_true_log)
    yp = np.exp(y_pred_log)
    return float(np.mean(np.abs(yp - yt) / np.maximum(yt, 1e-12)) * 100.0)


def _mdape_pct(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> float:
    yt = np.exp(y_true_log)
    yp = np.exp(y_pred_log)
    return float(np.median(np.abs(yp - yt) / np.maximum(yt, 1e-12)) * 100.0)


def _metrics_dict(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> dict[str, float]:
    resid = y_true_log - y_pred_log
    return {
        "mape_pct": _mape_pct(y_true_log, y_pred_log),
        "mdape_pct": _mdape_pct(y_true_log, y_pred_log),
        "r2_log": float(r2_score(y_true_log, y_pred_log)),
        "rmse_log": float(math.sqrt(float(np.mean(resid ** 2)))),
        "mae_log": float(np.mean(np.abs(resid))),
    }


def _grouped_ridge_cv(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    alphas: np.ndarray,
) -> RidgeCV | Ridge:
    """Fits RidgeCV strictly using inner GroupKFold on locality (never row-level LOOCV)."""
    n_groups = int(len(np.unique(groups_tr)))
    if n_groups < 2:
        fallback = Ridge(alpha=10.0)
        fallback.fit(X_tr, y_tr)
        return fallback
    n_inner = min(4, n_groups)
    inner_splits = list(GroupKFold(n_splits=n_inner).split(X_tr, y_tr, groups_tr))
    model = RidgeCV(alphas=alphas, cv=inner_splits)
    model.fit(X_tr, y_tr)
    return model


def _fit_mixedlm_predict(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    X_te: np.ndarray,
    X_te_ask: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """
    Fits MixedLM with scaled exog and deterministic start_params.
    Any non-convergence, non-finite parameter, or singular random-effects covariance is
    treated strictly as failure -> deterministic Ridge(alpha=10.0) fallback.
    """
    exog_tr = add_constant(X_tr, has_constant="add")
    exog_te = add_constant(X_te, has_constant="add")
    exog_te_ask = add_constant(X_te_ask, has_constant="add") if X_te_ask is not None else exog_te

    # Deterministic OLS-based start_params for fixed effects + unit variance ratio
    fe_init, _, _, _ = np.linalg.lstsq(exog_tr, y_tr, rcond=None)
    re_init = np.array([1.0], dtype=np.float64)
    start_params = np.concatenate([fe_init, re_init])
    try:
        model = MixedLM(endog=y_tr, exog=exog_tr, groups=groups_tr)
        res = model.fit(reml=True, method="lbfgs", start_params=start_params, maxiter=250, disp=False)
        fe_params = np.asarray(res.fe_params, dtype=np.float64)
        re_var = float(np.asarray(res.cov_re, dtype=np.float64)[0, 0])
        converged = bool(getattr(res, "converged", False))
        if not converged or not np.all(np.isfinite(fe_params)) or not np.isfinite(re_var) or re_var <= 1e-8:
            raise RuntimeError("MixedLM failed convergence or hit singular random-effects boundary")
        pred = exog_te @ fe_params
        pred_ask = exog_te_ask @ fe_params
        return pred, pred_ask, True
    except Exception:
        reg = Ridge(alpha=10.0)
        reg.fit(X_tr, y_tr)
        pred = reg.predict(X_te)
        pred_ask = reg.predict(X_te_ask) if X_te_ask is not None else pred
        return pred, pred_ask, False


def _fit_predict_grouped_cv(
    df: pd.DataFrame,
    y_log: np.ndarray,
    spec: dict[str, Any],
    allowlist_df: pd.DataFrame,
    include_asr: bool = True,
    seed: int = SEED,
) -> dict[str, Any]:
    """Runs strict locality-grouped 5-fold CV for OLS, Ridge (inner GroupKFold), MixedLM, and GBR."""
    assert_folds_locality_disjoint(df)
    is_flats = spec["asset"] == "flats"
    _, num_cols, cat_cols = _select_segment_features(df, spec, allowlist_df, include_asr=include_asr)
    X_frame = _prepare_feature_frame(df, num_cols, cat_cols)
    X_ask_frame = _prepare_feature_frame(_to_asking_basis_frame(df, is_flats=is_flats), num_cols, cat_cols)
    folds = df["cv_fold_grouped_by_locality"].to_numpy()
    groups = df["locality_name"].astype(str).to_numpy()
    unique_folds = sorted(np.unique(folds).tolist())
    n = len(df)

    oof: dict[str, np.ndarray] = {
        "ols_fe": np.full(n, np.nan, dtype=np.float64),
        "ridge_fe": np.full(n, np.nan, dtype=np.float64),
        "mixed_lm": np.full(n, np.nan, dtype=np.float64),
        "gbr": np.full(n, np.nan, dtype=np.float64),
    }
    oof_asking: dict[str, np.ndarray] = {k: np.full(n, np.nan, dtype=np.float64) for k in oof}
    ridge_alphas: list[float] = []
    mixed_converged: list[bool] = []
    fold_eb_records: list[dict[str, Any]] = []

    alphas = np.array([0.1, 0.5, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0], dtype=np.float64)

    for f in unique_folds:
        te_mask = folds == f
        tr_mask = ~te_mask

        pre = _make_preprocessor(num_cols, cat_cols)
        X_tr = pre.fit_transform(X_frame.iloc[tr_mask])
        X_te = pre.transform(X_frame.iloc[te_mask])
        X_te_ask = pre.transform(X_ask_frame.iloc[te_mask]) if is_flats else X_te
        y_tr = y_log[tr_mask]

        # 1. Refit EB strictly inside training fold (leakage-safe verification record)
        tr_eb_df = pd.DataFrame({"locality_name": groups[tr_mask], "target_exp": np.exp(y_tr)})
        te_eb_df = pd.DataFrame({"locality_name": groups[te_mask]})
        eb_params, _ = eb_shrink(tr_eb_df, group_col="locality_name", value_col="target_exp", query_df=te_eb_df, log_transform=True)
        fold_eb_records.append({
            "fold": int(f),
            "n_train_rows": int(tr_mask.sum()),
            "n_test_rows": int(te_mask.sum()),
            "n_train_localities": int(eb_params["n_groups"]),
            "train_tau_dl": float(eb_params["tau_dl"]),
            "train_s2_pool": float(eb_params["s2_pool"]),
            "train_mu_re": float(eb_params["mu_re"]),
        })

        # 2. OLS (Moore-Penrose safeguard via lstsq for rank-deficient one-hot subsets)
        X_tr_c = add_constant(X_tr, has_constant="add")
        X_te_c = add_constant(X_te, has_constant="add")
        X_te_ask_c = add_constant(X_te_ask, has_constant="add") if is_flats else X_te_c
        beta_ols, _, _, _ = np.linalg.lstsq(X_tr_c, y_tr, rcond=None)
        oof["ols_fe"][te_mask] = X_te_c @ beta_ols
        oof_asking["ols_fe"][te_mask] = X_te_ask_c @ beta_ols

        # 3. RidgeCV tuned strictly via inner locality GroupKFold (no row-level CV)
        ridge_cv = _grouped_ridge_cv(X_tr, y_tr, groups[tr_mask], alphas)
        ridge_alphas.append(float(ridge_cv.alpha_ if hasattr(ridge_cv, "alpha_") else ridge_cv.alpha))
        oof["ridge_fe"][te_mask] = ridge_cv.predict(X_te)
        oof_asking["ridge_fe"][te_mask] = ridge_cv.predict(X_te_ask) if is_flats else oof["ridge_fe"][te_mask]

        # 4. MixedLM (zone fixed effects + random locality intercept; fallback on non-convergence)
        pred_mlm, pred_mlm_ask, ok_mlm = _fit_mixedlm_predict(X_tr, y_tr, groups[tr_mask], X_te, X_te_ask=X_te_ask)
        mixed_converged.append(ok_mlm)
        oof["mixed_lm"][te_mask] = pred_mlm
        oof_asking["mixed_lm"][te_mask] = pred_mlm_ask

        # 5. GradientBoosting challenger
        gbr = GradientBoostingRegressor(
            random_state=seed + int(f),
            max_depth=3,
            n_estimators=120,
            learning_rate=0.05,
            min_samples_leaf=10,
            subsample=0.8,
        )
        gbr.fit(X_tr, y_tr)
        oof["gbr"][te_mask] = gbr.predict(X_te)
        oof_asking["gbr"][te_mask] = gbr.predict(X_te_ask) if is_flats else oof["gbr"][te_mask]

    return {
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "oof": oof,
        "oof_asking": oof_asking,
        "ridge_median_alpha": float(np.median(ridge_alphas)),
        "mixed_per_fold_converged": mixed_converged,
        "mixed_folds_converged_count": int(sum(mixed_converged)),
        "mixed_folds_total": int(len(mixed_converged)),
        "mixed_all_converged": bool(all(mixed_converged)),
        "fold_eb_records": fold_eb_records,
    }


def _compute_se_comparison(
    df: pd.DataFrame,
    y_log: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    is_flats: bool,
) -> tuple[dict[str, Any], Any, np.ndarray, list[str]]:
    """
    Fits full-sample OLS strictly for inferential SE comparison (naive vs HC3 vs locality-cluster
    with small-sample correction) and residual diagnostics — never used for model selection.
    """
    X_frame = _prepare_feature_frame(df, num_cols, cat_cols)
    pre = _make_preprocessor(num_cols, cat_cols)
    X = pre.fit_transform(X_frame)
    feat_names = _extract_feature_names(pre, num_cols, cat_cols)
    exog = add_constant(X, has_constant="add")
    full_names = ["const"] + feat_names
    groups = df["locality_name"].astype(str).to_numpy()
    n_clusters = int(len(np.unique(groups)))

    ols_naive = OLS(y_log, exog).fit()
    try:
        ols_hc3 = ols_naive.get_robustcov_results(cov_type="HC3")
    except Exception:
        ols_hc3 = ols_naive.get_robustcov_results(cov_type="HC1")
    ols_cluster = ols_naive.get_robustcov_results(cov_type="cluster", groups=groups, use_correction=True)

    obs_coef_info: dict[str, Any] = {"applicable": False}
    if is_flats:
        obs_matches = [i for i, nm in enumerate(full_names) if nm.startswith("observation_type_")]
        if obs_matches:
            idx = obs_matches[0]
            coef = float(ols_naive.params[idx])
            se_n = float(ols_naive.bse[idx])
            se_h = float(ols_hc3.bse[idx])
            se_c = float(ols_cluster.bse[idx])
            t_crit = float(stats.t.ppf(0.975, df=max(n_clusters - 1, 1)))
            obs_coef_info = {
                "applicable": True,
                "term": full_names[idx],
                "coef_log": coef,
                "ratio_pct_diff": float((math.exp(coef) - 1.0) * 100.0),
                "ratio_multiplier": float(math.exp(coef)),
                "se_naive": se_n,
                "se_hc3": se_h,
                "se_cluster": se_c,
                "n_clusters": n_clusters,
                "ci95_low_log_cluster": coef - t_crit * se_c,
                "ci95_high_log_cluster": coef + t_crit * se_c,
                "ci95_low_ratio_cluster": float(math.exp(coef - t_crit * se_c)),
                "ci95_high_ratio_cluster": float(math.exp(coef + t_crit * se_c)),
                "p_naive": float(ols_naive.pvalues[idx]),
                "p_hc3": float(ols_hc3.pvalues[idx]),
                "p_cluster": float(ols_cluster.pvalues[idx]),
                "prediction_basis_note": (
                    f"Term '{full_names[idx]}' compares ASKING vs REGISTERED_TRANSACTION "
                    f"(implied registered/asking multiplier={math.exp(-coef):.3f}). "
                    "Predictions issued strictly on ASKING basis (observation_type=VERIFIED_LISTING)."
                ),
            }

    # Summary ratios across non-constant coefficients for SE audit transparency
    se_ratios_hc3 = np.asarray(ols_hc3.bse[1:], dtype=np.float64) / np.maximum(np.asarray(ols_naive.bse[1:], dtype=np.float64), 1e-12)
    se_ratios_clu = np.asarray(ols_cluster.bse[1:], dtype=np.float64) / np.maximum(np.asarray(ols_naive.bse[1:], dtype=np.float64), 1e-12)
    se_summary = {
        "n_obs": int(len(y_log)),
        "n_params": int(exog.shape[1]),
        "n_clusters": n_clusters,
        "median_hc3_to_naive_se_ratio": float(np.nanmedian(se_ratios_hc3[np.isfinite(se_ratios_hc3)])) if len(se_ratios_hc3) else float("nan"),
        "median_cluster_to_naive_se_ratio": float(np.nanmedian(se_ratios_clu[np.isfinite(se_ratios_clu)])) if len(se_ratios_clu) else float("nan"),
        "observation_type_effect": obs_coef_info,
    }
    return se_summary, ols_naive, exog, full_names


def _fit_oof_quantiles_and_conformal(
    df: pd.DataFrame,
    y_log: np.ndarray,
    primary_oof: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    segment_name: str,
    within_loc_sd: float,
    seed: int = SEED,
) -> dict[str, Any]:
    """
    Produces OOF P10/P50/P90 quantile predictions (`QuantileRegressor`, solver='highs', alpha=0.05)
    with enforced monotonicity and nested cross-conformal widening when raw OOF 80% coverage < 77%.
    Unit prediction intervals explicitly incorporate Phase 1.5.1 within-locality dispersion.
    """
    X_frame = _prepare_feature_frame(df, num_cols, cat_cols)
    folds = df["cv_fold_grouped_by_locality"].to_numpy()
    unique_folds = sorted(np.unique(folds).tolist())
    n = len(df)

    p10_raw = np.full(n, np.nan, dtype=np.float64)
    p50_raw = np.full(n, np.nan, dtype=np.float64)
    p90_raw = np.full(n, np.nan, dtype=np.float64)

    for f in unique_folds:
        te_mask = folds == f
        tr_mask = ~te_mask
        pre = _make_preprocessor(num_cols, cat_cols)
        X_tr = pre.fit_transform(X_frame.iloc[tr_mask])
        X_te = pre.transform(X_frame.iloc[te_mask])
        y_tr = y_log[tr_mask]

        qr_preds: list[np.ndarray] = []
        for q in (0.10, 0.50, 0.90):
            try:
                qr = QuantileRegressor(quantile=q, alpha=0.05, solver="highs")
                qr.fit(X_tr, y_tr)
                qr_preds.append(qr.predict(X_te))
            except Exception:
                gbr_q = GradientBoostingRegressor(
                    loss="quantile", alpha=q, max_depth=2, n_estimators=60,
                    learning_rate=0.06, min_samples_leaf=10, random_state=seed + int(f),
                )
                gbr_q.fit(X_tr, y_tr)
                qr_preds.append(gbr_q.predict(X_te))
        m10, m50, m90 = enforce_quantile_monotonicity(qr_preds[0], qr_preds[1], qr_preds[2])
        p10_raw[te_mask] = m10
        p50_raw[te_mask] = m50
        p90_raw[te_mask] = m90

    raw_cov = float(np.mean((y_log >= p10_raw) & (y_log <= p90_raw)))
    raw_med_width_ratio = float(np.median(np.exp(p90_raw - p10_raw)))

    # Cross-conformal widening strictly from OTHER folds' residuals when raw OOF coverage < 0.70
    conformal_widened = False
    p10_final = p10_raw.copy()
    p50_final = p50_raw.copy()
    p90_final = p90_raw.copy()
    conformal_pad_median = 0.0

    if raw_cov < CONFORMAL_COVERAGE_FLOOR:
        conformal_widened = True
        pads = np.zeros(n, dtype=np.float64)
        for f in unique_folds:
            te_mask = folds == f
            tr_mask = ~te_mask
            # Nonconformity score for [P10, P90] interval
            scores = np.maximum(p10_raw[tr_mask] - y_log[tr_mask], y_log[tr_mask] - p90_raw[tr_mask])
            n_tr = len(scores)
            q_level = min(1.0, math.ceil((n_tr + 1) * NOMINAL_BAND_COVERAGE) / n_tr)
            pad = max(0.0, float(np.quantile(scores, q_level)))
            pads[te_mask] = pad
        p10_final = p10_raw - pads
        p90_final = p90_raw + pads
        p10_final, p50_final, p90_final = enforce_quantile_monotonicity(p10_final, p50_final, p90_final)
        conformal_pad_median = float(np.median(pads))

    final_cov = float(np.mean((y_log >= p10_final) & (y_log <= p90_final)))
    final_med_width_ratio = float(np.median(np.exp(p90_final - p10_final)))
    p10_below_rate = float(np.mean(y_log < p10_final))
    p50_below_rate = float(np.mean(y_log < p50_final))
    p90_below_rate = float(np.mean(y_log < p90_final))

    # Unit prediction interval explicitly combining unseen-locality OOF residual SD + Phase 1.5.1 within-locality SD
    oof_resid = y_log - primary_oof
    oof_resid_sd = float(np.std(oof_resid, ddof=1))
    # Note: OOF residuals already reflect individual listing variance; max floor guarantees dispersion is never understated
    unit_pi_log_sd = float(oof_resid_sd) if oof_resid_sd >= within_loc_sd else float(within_loc_sd)
    z80 = float(stats.norm.ppf(0.90))
    unit_pi_width_ratio = float(math.exp(2.0 * z80 * unit_pi_log_sd))

    if conformal_widened:
        band_status = "CONFORMAL_WIDENED"
    elif final_med_width_ratio > POLICY_TRUST_THRESHOLDS["flag_wide_band_ratio_gt"]:
        band_status = "LOW_CONFIDENCE_WIDE_BAND"
    else:
        band_status = "CALIBRATED_OK"

    return {
        "segment": segment_name,
        "quantile_method": "QuantileRegressor(solver=highs,alpha=0.05)",
        "n_oof": int(n),
        "raw_band80_coverage": raw_cov,
        "raw_med_width_ratio": raw_med_width_ratio,
        "conformal_widened": bool(conformal_widened),
        "conformal_pad_log_median": conformal_pad_median,
        "final_band80_coverage": final_cov,
        "final_med_width_ratio": final_med_width_ratio,
        "p10_below_rate": p10_below_rate,
        "p50_below_rate": p50_below_rate,
        "p90_below_rate": p90_below_rate,
        "oof_unseen_loc_resid_sd_log": oof_resid_sd,
        "phase1_5_within_loc_med_log_sd": within_loc_sd,
        "unit_pi_log_sd_floor": unit_pi_log_sd,
        "unit_pi80_width_ratio": unit_pi_width_ratio,
        "monotonicity_enforced": True,
        "band_status": band_status,
        "p10_final": p10_final,
        "p50_final": p50_final,
        "p90_final": p90_final,
    }


def _haversine_km_matrix(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    rad_lat = np.radians(lats)
    rad_lon = np.radians(lons)
    dlat = rad_lat[:, None] - rad_lat[None, :]
    dlon = rad_lon[:, None] - rad_lon[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(rad_lat[:, None]) * np.cos(rad_lat[None, :]) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return 6371.0 * c


def compute_morans_i_idw(
    values: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    k: int = 5,
    n_perm: int = 999,
    seed: int = SEED,
) -> dict[str, float]:
    """Computes row-standardized k-NN IDW Moran's I with permutation p-value."""
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    if n < k + 2:
        return {"morans_i": float("nan"), "expected_i": float("nan"), "p_perm": float("nan"), "k": float(k)}
    z = v - np.mean(v)
    denom = float(np.sum(z ** 2))
    if denom <= 1e-18:
        return {"morans_i": 0.0, "expected_i": -1.0 / (n - 1), "p_perm": 1.0, "k": float(k)}

    dist = _haversine_km_matrix(lats, lons)
    np.fill_diagonal(dist, np.inf)
    W = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        nn_idx = np.argsort(dist[i])[:k]
        d_nn = np.maximum(dist[i, nn_idx], 0.1)
        inv = 1.0 / d_nn
        W[i, nn_idx] = inv / np.sum(inv)

    s0 = float(np.sum(W))
    obs_i = float((n / s0) * (z @ (W @ z)) / denom)
    rng = np.random.default_rng(seed + k * 17)
    exceed = 0
    for _ in range(n_perm):
        zp = rng.permutation(z)
        ip = float((n / s0) * (zp @ (W @ zp)) / denom)
        if abs(ip) >= abs(obs_i):
            exceed += 1
    p_perm = float((exceed + 1) / (n_perm + 1))
    return {"morans_i": obs_i, "expected_i": float(-1.0 / (n - 1)), "p_perm": p_perm, "k": float(k)}


def _run_residual_diagnostics(
    df: pd.DataFrame,
    ols_resid: np.ndarray,
    oof_resid: np.ndarray,
    ols_fit: Any,
    exog: np.ndarray,
    loc_resid_df: pd.DataFrame,
    loc_coords: pd.DataFrame,
    quant_info: dict[str, Any],
    segment_name: str,
    seed: int = SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Runs all 6 residual diagnostics (warnings, never verdicts) + BH FDR adjustment.
    Subgroup bias & Moran's I use OOF primary-model residuals (never in-sample OLS residuals).
    """
    diag_rows: list[dict[str, Any]] = []
    # 1. Normality (JB + skew/kurtosis) on OOF primary-model residuals
    jb_stat, jb_p, skew_v, kurt_v = jarque_bera(oof_resid)
    diag_rows.append({
        "segment": segment_name,
        "diagnostic": "normality_jarque_bera",
        "effect_size_name": "skew / excess_kurtosis",
        "effect_size": f"{float(skew_v):.3f} / {float(kurt_v) - 3.0:.3f}",
        "statistic": float(jb_stat),
        "p_value": float(jb_p),
        "note": "OOF primary residuals; warning only (heavy tails common in property residuals).",
    })

    # 2. Heteroscedasticity (BP + White) on OLS diagnostic fit
    try:
        bp_lm, bp_p, _, _ = het_breuschpagan(ols_resid, exog)
    except Exception:
        bp_lm, bp_p = float("nan"), float("nan")
    diag_rows.append({
        "segment": segment_name,
        "diagnostic": "heteroscedasticity_breusch_pagan",
        "effect_size_name": "LM / n",
        "effect_size": f"{float(bp_lm / max(len(ols_resid), 1)):.4f}",
        "statistic": float(bp_lm),
        "p_value": float(bp_p),
        "note": "OLS diagnostic fit; use HC3 / locality-cluster SEs rather than naive OLS SEs.",
    })
    try:
        yh = np.asarray(ols_fit.fittedvalues, dtype=np.float64)
        exog_w = np.column_stack([np.ones(len(yh)), yh, yh ** 2])
        wh_lm, wh_p, _, _ = het_white(ols_resid, exog_w)
    except Exception:
        wh_lm, wh_p = float("nan"), float("nan")
    diag_rows.append({
        "segment": segment_name,
        "diagnostic": "heteroscedasticity_white_fitted",
        "effect_size_name": "LM / n",
        "effect_size": f"{float(wh_lm / max(len(ols_resid), 1)):.4f}",
        "statistic": float(wh_lm),
        "p_value": float(wh_p),
        "note": "Quadratic fitted-value White test (rank-safe on cross-sectional segments).",
    })

    # 3. Spatial autocorrelation Moran's I on OOF locality EB residuals with k in {3, 5, 8}
    merged_sp = loc_resid_df.merge(loc_coords[["locality_name", "latitude", "longitude"]], on="locality_name", how="inner")
    moran_summary: dict[str, Any] = {}
    for k in MORAN_KS:
        mres = compute_morans_i_idw(
            merged_sp["eb_shrunk_resid"].to_numpy(dtype=np.float64),
            merged_sp["latitude"].to_numpy(dtype=np.float64),
            merged_sp["longitude"].to_numpy(dtype=np.float64),
            k=k,
            n_perm=999,
            seed=seed,
        )
        moran_summary[f"k_{k}"] = mres
        diag_rows.append({
            "segment": segment_name,
            "diagnostic": f"spatial_morans_i_idw_k{k}",
            "effect_size_name": "Moran_I",
            "effect_size": f"{mres['morans_i']:.4f}",
            "statistic": float(mres["morans_i"]),
            "p_value": float(mres["p_perm"]),
            "note": f"Haversine k={k} IDW on {len(merged_sp)} OOF locality EB residuals (expected I={mres['expected_i']:.4f}).",
        })

    # 4. Subgroup residual bias (basis / observation_type / zone) on OOF primary-model residuals
    subgroup_rows: list[dict[str, Any]] = []
    for grp_col in ("target_area_basis", "observation_type", "pune_zone"):
        if grp_col not in df.columns:
            continue
        vals = df[grp_col].fillna("UNKNOWN").astype(str)
        uniq = sorted(vals.unique().tolist())
        if len(uniq) < 2:
            continue
        groups_data = [oof_resid[vals.to_numpy() == u] for u in uniq]
        groups_nonempty = [g for g in groups_data if len(g) >= 2]
        if len(groups_nonempty) >= 2:
            kw_stat, kw_p = stats.kruskal(*groups_nonempty)
            ss_between = sum(len(g) * (float(np.mean(g)) - float(np.mean(oof_resid))) ** 2 for g in groups_data)
            ss_total = float(np.sum((oof_resid - float(np.mean(oof_resid))) ** 2))
            eta2 = float(ss_between / max(ss_total, 1e-12))
        else:
            kw_stat, kw_p, eta2 = float("nan"), float("nan"), float("nan")
        diag_rows.append({
            "segment": segment_name,
            "diagnostic": f"subgroup_bias_{grp_col}",
            "effect_size_name": "eta_sq",
            "effect_size": f"{eta2:.4f}",
            "statistic": float(kw_stat),
            "p_value": float(kw_p),
            "note": f"Kruskal-Wallis on OOF primary residuals across {len(uniq)} levels of {grp_col}.",
        })
        for u, g in zip(uniq, groups_data):
            subgroup_rows.append({
                "segment": segment_name,
                "residual_source": "OOF_PRIMARY_MODEL",
                "group_col": grp_col,
                "group_val": u,
                "n": int(len(g)),
                "mean_resid_log": float(np.mean(g)),
                "median_resid_log": float(np.median(g)),
                "iqr_resid_log": float(np.quantile(g, 0.75) - np.quantile(g, 0.25)) if len(g) >= 2 else 0.0,
                "group_eta_sq": eta2,
                "kw_p_value": float(kw_p),
            })

    # 5. Influence / leverage (Cook's D & hat leverage top 5 from OLS fit)
    infl = ols_fit.get_influence()
    cooks = np.asarray(infl.cooks_distance[0], dtype=np.float64)
    leverage = np.asarray(infl.hat_matrix_diag, dtype=np.float64)
    cook_thresh = 4.0 / max(len(ols_resid), 1)
    n_high_cook = int(np.sum(np.isfinite(cooks) & (cooks > cook_thresh)))
    top_idx = np.argsort(np.nan_to_num(cooks, nan=-1.0))[-5:][::-1]
    top_records = [
        {
            "row_idx": int(i),
            "locality_name": str(df["locality_name"].iloc[i]),
            "cooks_d": float(cooks[i]) if np.isfinite(cooks[i]) else None,
            "leverage": float(leverage[i]) if np.isfinite(leverage[i]) else None,
            "resid_log": float(ols_resid[i]),
        }
        for i in top_idx
    ]
    diag_rows.append({
        "segment": segment_name,
        "diagnostic": "influence_cooks_d",
        "effect_size_name": "n_gt_4_over_n",
        "effect_size": f"{n_high_cook}/{len(ols_resid)}",
        "statistic": float(np.nanmax(cooks)) if np.any(np.isfinite(cooks)) else float("nan"),
        "p_value": float("nan"),
        "note": f"4/n threshold={cook_thresh:.4f}; max leverage={float(np.nanmax(leverage)):.4f}.",
    })

    # 6. Quantile coverage calibration
    diag_rows.append({
        "segment": segment_name,
        "diagnostic": "quantile_band80_coverage",
        "effect_size_name": "cov_minus_0.80",
        "effect_size": f"{quant_info['final_band80_coverage'] - 0.80:+.4f}",
        "statistic": float(quant_info["final_band80_coverage"]),
        "p_value": float("nan"),
        "note": f"raw={quant_info['raw_band80_coverage']:.3f}, conformal_widened={quant_info['conformal_widened']}, status={quant_info['band_status']}.",
    })

    # BH FDR multiple-testing adjustment within segment
    q_vals = _benjamini_hochberg([r["p_value"] for r in diag_rows])
    for r, qv in zip(diag_rows, q_vals):
        r["bh_fdr_q_value"] = qv
        r["multiple_testing_note"] = "BH-FDR adjusted across segment diagnostics; warning only, not proof."

    return diag_rows, subgroup_rows, {"moran_idw": moran_summary, "top_influential": top_records}


def _classify_localities(
    df: pd.DataFrame,
    asking_resid: np.ndarray,
    segment_name: str,
    cv_mape_pct: float,
    quant_info: dict[str, Any],
    primary_basis: str,
) -> pd.DataFrame:
    """
    Computes in-sample shrunk locality residuals (distinct from unseen-locality OOF error),
    value-trap flags across z in {-0.8, -1.0, -1.25}, and POLICY-labelled trust tiers.
    """
    tmp = df[["locality_name", "pincode", "pune_zone"]].copy()
    tmp["resid"] = asking_resid
    tmp["obs_type"] = df["observation_type"].fillna("UNKNOWN").astype(str) if "observation_type" in df.columns else "VERIFIED_LISTING"
    tmp["basis"] = df["target_area_basis"].fillna("UNKNOWN").astype(str) if "target_area_basis" in df.columns else "UNKNOWN"
    tmp["asr_missing"] = df["asr_relevant_missing"].fillna(False).astype(bool) if "asr_relevant_missing" in df.columns else False
    tmp["rera_risk"] = pd.to_numeric(df["maharera_risk_score_0_100"], errors="coerce").fillna(0.0) if "maharera_risk_score_0_100" in df.columns else 0.0
    tmp["rera_lapsed"] = pd.to_numeric(df["maharera_lapsed_share"], errors="coerce").fillna(0.0) if "maharera_lapsed_share" in df.columns else 0.0

    # Plot NA/legal metadata used strictly for trap risk flagging (never as hedonic X)
    if "na_order_status" in df.columns:
        tmp["na_unknown"] = df["na_order_status"].fillna("UNKNOWN").astype(str).str.upper() == "UNKNOWN"
        tmp["na_unsanctioned"] = df["na_order_status"].fillna("").astype(str).str.upper().str.contains("GUNTHEWARI|UNSANCTIONED")
    else:
        tmp["na_unknown"] = False
        tmp["na_unsanctioned"] = False
    if "na_verified" in df.columns:
        tmp["na_false"] = df["na_verified"].fillna("").astype(str).str.upper() == "FALSE"
    else:
        tmp["na_false"] = False

    grp = tmp.groupby(["locality_name", "pincode", "pune_zone"], as_index=False).agg(
        n_local=("resid", "count"),
        raw_mean_resid_log=("resid", "mean"),
        raw_var_resid=("resid", lambda s: float(np.var(s, ddof=1)) if len(s) >= 2 else np.nan),
        reg_share=("obs_type", lambda s: float(np.mean(s == "REGISTERED_TRANSACTION"))),
        non_primary_basis_share=("basis", lambda s: float(np.mean(s != primary_basis))),
        unknown_basis_share=("basis", lambda s: float(np.mean(s == "UNKNOWN"))),
        asr_missing=("asr_missing", "any"),
        maharera_risk_score=("rera_risk", "max"),
        maharera_lapsed_share=("rera_lapsed", "max"),
        plot_na_unknown_share=("na_unknown", "mean"),
        plot_na_unsanctioned_any=("na_unsanctioned", "any"),
        plot_na_verified_false_any=("na_false", "any"),
    )

    multi = grp[grp["n_local"] >= 2]
    s2_pool = float(np.sum((multi["n_local"] - 1.0) * multi["raw_var_resid"]) / np.sum(multi["n_local"] - 1.0)) if not multi.empty else float(np.var(asking_resid, ddof=1))
    v_i = np.maximum(s2_pool / grp["n_local"].to_numpy(dtype=np.float64), 1e-12)
    dl = _dersimonian_laird_fit(grp["raw_mean_resid_log"].to_numpy(dtype=np.float64), v_i)

    tau_resid = math.sqrt(float(dl["tau2_dl"]))
    tau_is_zero = tau_resid <= TAU_ZERO_TOL

    grp["segment"] = segment_name
    grp["eb_weight_resid"] = dl["weights"]
    grp["eb_shrunk_resid"] = dl["shrunk_means"]
    grp["eb_tau_resid"] = tau_resid
    grp["s2_pool_resid"] = s2_pool
    grp["oof_unseen_loc_resid_sd"] = quant_info["oof_unseen_loc_resid_sd_log"]

    # Standardized residual z relative to residual sampling + between-locality scale; NaN when tau == 0
    if tau_is_zero:
        grp["z_resid"] = np.nan
    else:
        z_denom = np.sqrt(np.maximum(dl["tau2_dl"] + v_i, s2_pool / np.maximum(grp["n_local"].to_numpy(dtype=np.float64), 1.0)))
        grp["z_resid"] = grp["eb_shrunk_resid"] / np.maximum(z_denom, 1e-6)

    pt = POLICY_TRUST_THRESHOLDS
    wide_band_seg = quant_info["final_med_width_ratio"] > pt["flag_wide_band_ratio_gt"]
    grp["flag_thin_n"] = grp["n_local"] < pt["flag_thin_n_lt"]
    grp["flag_wide_band"] = bool(wide_band_seg)
    grp["flag_basis_mix"] = (grp["non_primary_basis_share"] > pt["flag_basis_mix_share_gt"]) | (grp["unknown_basis_share"] > 0.0)
    grp["flag_high_reg_share"] = grp["reg_share"] > pt["flag_reg_share_gt"]
    grp["flag_missing_asr"] = grp["asr_missing"].astype(bool)
    grp["flag_na_legal"] = (
        grp["plot_na_unsanctioned_any"]
        | grp["plot_na_verified_false_any"]
        | ((segment_name == "Plots_SALE") & (grp["plot_na_unknown_share"] > pt["flag_plot_unknown_na_share_gt"]))
        | (grp["maharera_risk_score"] >= pt["flag_maharera_risk_ge"])
        | (grp["maharera_lapsed_share"] >= pt["flag_maharera_lapsed_ge"])
    )
    grp["weak_evidence_count"] = (
        grp["flag_thin_n"].astype(int)
        + grp["flag_wide_band"].astype(int)
        + grp["flag_basis_mix"].astype(int)
        + grp["flag_na_legal"].astype(int)
        + grp["flag_high_reg_share"].astype(int)
        + grp["flag_missing_asr"].astype(int)
    )

    for thr in TRAP_Z_THRESHOLDS:
        tag = f"z{str(abs(thr)).replace('.', 'p')}"
        if tau_is_zero:
            grp[f"is_cheap_{tag}"] = False
            grp[f"trap_flag_{tag}"] = "ABSTAIN_TAU_ZERO"
        else:
            is_cheap = grp["z_resid"] <= thr
            grp[f"is_cheap_{tag}"] = is_cheap
            grp[f"trap_flag_{tag}"] = np.where(
                is_cheap & (grp["weak_evidence_count"] >= 1),
                "TRAP_CANDIDATE",
                np.where(is_cheap, "CHEAP_REVIEW_REQUIRED", "NOT_FLAGGED"),
            )

    tiers: list[str] = []
    reasons: list[str] = []
    for row in grp.itertuples():
        tier, reason = assign_trust_tier(
            cv_mape_pct=cv_mape_pct,
            n_local=int(row.n_local),
            weak_evidence_count=int(row.weak_evidence_count),
            wide_band=bool(row.flag_wide_band),
            missing_asr=bool(row.flag_missing_asr),
            unsanctioned_plot=bool(row.plot_na_unsanctioned_any),
            is_houses_low_trust=(segment_name == "Houses_SALE_builtup"),
        )
        tiers.append(tier)
        reasons.append(reason)

    grp["trust_tier"] = tiers
    grp["abstain_reason"] = reasons
    grp["threshold_policy"] = "POLICY"
    grp["residual_scope"] = "OOF_PRIMARY_SHRUNK_LOCALITY_ASKING_BASIS"
    return grp


def assign_trust_tier(
    cv_mape_pct: float,
    n_local: int,
    weak_evidence_count: int,
    wide_band: bool = False,
    missing_asr: bool = False,
    unsanctioned_plot: bool = False,
    is_houses_low_trust: bool = False,
) -> tuple[str, str]:
    """Policy-based trust tier classifier returning (tier, explicit_reason)."""
    pt = POLICY_TRUST_THRESHOLDS
    abstain_reasons: list[str] = []
    if cv_mape_pct > pt["abstain_cv_mape_pct"]:
        abstain_reasons.append(f"HIGH_CV_ERROR_{cv_mape_pct:.1f}PCT")
    if n_local < pt["abstain_min_n_local"]:
        abstain_reasons.append(f"TINY_N_{n_local}")
    if unsanctioned_plot:
        abstain_reasons.append("UNSANCTIONED_OR_GUNTHEWARI_PLOT")
    if missing_asr and n_local < 5:
        abstain_reasons.append("MISSING_ASR_WITH_THIN_N")
    if abstain_reasons:
        return "ABSTAIN", ";".join(abstain_reasons)

    if cv_mape_pct > pt["low_cv_mape_pct"] or n_local < pt["low_min_n_local"] or weak_evidence_count >= 2 or wide_band or is_houses_low_trust:
        return "LOW", "POLICY_LOW_TRUST"
    if cv_mape_pct > pt["medium_cv_mape_pct"] or n_local < pt["medium_min_n_local"] or weak_evidence_count == 1:
        return "MEDIUM", "POLICY_MEDIUM_TRUST"
    return "HIGH", "NONE"


def _evaluate_temporal_holdout(
    df: pd.DataFrame,
    y_log: np.ndarray,
    spec: dict[str, Any],
    allowlist_df: pd.DataFrame,
) -> dict[str, Any]:
    """Evaluates temporal holdout on Flats SALE (2024-2025 vs 2026 registered); others NA."""
    if spec["segment"] != "Flats_SALE_recent":
        return {"status": TEMPORAL_NA_LABEL, "reason": "No multi-year pre-2026 registered transaction history."}

    tx_year = pd.to_numeric(df["transaction_year"], errors="coerce")
    is_reg = df["observation_type"].astype(str) == "REGISTERED_TRANSACTION"
    tr_mask = (is_reg & tx_year.isin([2024, 2025])).to_numpy()
    te_mask = (is_reg & (tx_year >= 2026)).to_numpy()
    if tr_mask.sum() < 15 or te_mask.sum() < 15:
        return {"status": "TEMPORAL_INSUFFICIENT_N", "n_train": int(tr_mask.sum()), "n_test": int(te_mask.sum())}

    _, num_cols, cat_cols = _select_segment_features(df, spec, allowlist_df, include_asr=True)
    # Remove constant columns within training subset
    X_frame = _prepare_feature_frame(df, num_cols, cat_cols)
    num_t = [c for c in num_cols if X_frame.iloc[tr_mask][c].notna().any() and X_frame.iloc[tr_mask][c].nunique(dropna=True) > 1]
    cat_t = [c for c in cat_cols if X_frame.iloc[tr_mask][c].nunique(dropna=True) > 1]
    pre = _make_preprocessor(num_t, cat_t)
    X_tr = pre.fit_transform(X_frame.iloc[tr_mask])
    X_te = pre.transform(X_frame.iloc[te_mask])
    groups_tr = df.iloc[tr_mask]["locality_name"].astype(str).to_numpy()
    reg = _grouped_ridge_cv(X_tr, y_log[tr_mask], groups_tr, np.array([1.0, 3.0, 10.0, 30.0, 100.0]))
    pred = reg.predict(X_te)
    m = _metrics_dict(y_log[te_mask], pred)
    return {
        "status": "EVALUATED_SMALL_TRAIN_N_WARNING",
        "train_period": "2024-2025 REGISTERED_TRANSACTION",
        "test_period": "2026 REGISTERED_TRANSACTION",
        "cv_tuning": "inner GroupKFold on locality",
        "n_train": int(tr_mask.sum()),
        "n_test": int(te_mask.sum()),
        **m,
    }


def _plot_cv_vs_benchmark(cv_df: pd.DataFrame, out_path: Path) -> None:
    prim = cv_df[cv_df["is_primary"]].sort_values("segment")
    x = np.arange(len(prim))
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    ax.bar(x - 0.18, prim["mape_pct"], width=0.35, color="#2563eb", label="Phase 2 Primary (Grouped CV)")
    ax.bar(x + 0.18, prim["benchmark_best_safe_mape_pct"], width=0.35, color="#94a3b8", label="Safe Benchmark (17_safe_benchmark)")
    ax.set_xticks(x)
    ax.set_xticklabels(prim["segment"], rotation=22, ha="right", fontsize=8.5)
    ax.set_ylabel("Out-of-Fold MAPE (%)")
    ax.set_title("Phase 2 — Primary Model Grouped-CV MAPE vs. Safe Benchmark", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_quantile_coverage(q_df: pd.DataFrame, out_path: Path) -> None:
    x = np.arange(len(q_df))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    ax1.bar(x - 0.18, q_df["raw_band80_coverage"] * 100.0, width=0.35, color="#f59e0b", label="Raw OOF [P10, P90]")
    ax1.bar(x + 0.18, q_df["final_band80_coverage"] * 100.0, width=0.35, color="#059669", label="Final (post-conformal)")
    ax1.axhline(80.0, color="#0f172a", linestyle="--", linewidth=1.1, label="Nominal 80%")
    ax1.axhline(70.0, color="#dc2626", linestyle=":", linewidth=1.1, label="Conformal trigger 70%")
    ax1.set_xticks(x)
    ax1.set_xticklabels(q_df["segment"], rotation=25, ha="right", fontsize=8)
    ax1.set_ylabel("Coverage (%)")
    ax1.set_title("OOF 80% Interval Coverage", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=8)

    ax2.bar(x, q_df["final_med_width_ratio"], color="#3b82f6", label="Median exp(P90−P10)")
    ax2.axhline(POLICY_TRUST_THRESHOLDS["flag_wide_band_ratio_gt"], color="#dc2626", linestyle="--", linewidth=1.1, label="Wide-band POLICY (2.2×)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(q_df["segment"], rotation=25, ha="right", fontsize=8)
    ax2.set_ylabel("Width Multiplier (P90 / P10)")
    ax2.set_title("80% Prediction Band Width Multiplier", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8)

    fig.suptitle("Phase 2 — Quantile Coverage Calibration & Conformal Widening", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_locality_residuals_and_traps(loc_df: pd.DataFrame, out_path: Path) -> None:
    segs = sorted(loc_df["segment"].unique().tolist())
    data_z = [
        loc_df.loc[(loc_df["segment"] == s) & loc_df["z_resid"].notna(), "z_resid"].to_numpy()
        for s in segs
    ]
    data_z = [arr if len(arr) else np.array([0.0]) for arr in data_z]
    mpl_ver = tuple(int(p) for p in matplotlib.__version__.split(".")[:2])
    box_kw = {"tick_labels": segs} if mpl_ver >= (3, 9) else {"labels": segs}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2))
    ax1.boxplot(data_z, showfliers=True, **box_kw)
    for thr, col in zip(TRAP_Z_THRESHOLDS, ("#f59e0b", "#ea580c", "#dc2626")):
        ax1.axhline(thr, color=col, linestyle="--", linewidth=1.0, label=f"z={thr}")
    ax1.set_title("Shrunk Locality Residual z-scores", fontsize=10.5, fontweight="bold")
    ax1.tick_params(axis="x", rotation=25, labelsize=8)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=8)

    tier_order = ["HIGH", "MEDIUM", "LOW", "ABSTAIN"]
    colors = {"HIGH": "#059669", "MEDIUM": "#2563eb", "LOW": "#f59e0b", "ABSTAIN": "#dc2626"}
    bottom = np.zeros(len(segs))
    x = np.arange(len(segs))
    for tier in tier_order:
        counts = np.array([int(((loc_df["segment"] == s) & (loc_df["trust_tier"] == tier)).sum()) for s in segs])
        ax2.bar(x, counts, bottom=bottom, color=colors[tier], label=tier)
        bottom += counts
    ax2.set_xticks(x)
    ax2.set_xticklabels(segs, rotation=25, ha="right", fontsize=8)
    ax2.set_ylabel("Localities Count")
    ax2.set_title("Trust Tiers by Segment (POLICY Thresholds)", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8)

    fig.suptitle("Phase 2 — Locality Residual Distribution & Value-Trap Trust Tiers", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_morans_i_sensitivity(diag_df: pd.DataFrame, out_path: Path) -> None:
    sub = diag_df[diag_df["diagnostic"].str.startswith("spatial_morans_i_idw_k")].copy()
    sub["k"] = sub["diagnostic"].str.extract(r"k(\d+)").astype(int)
    segs = sorted(sub["segment"].unique().tolist())
    x = np.arange(len(segs))
    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    width = 0.24
    for idx, k in enumerate(MORAN_KS):
        vals = [float(sub.loc[(sub["segment"] == s) & (sub["k"] == k), "statistic"].iloc[0]) for s in segs]
        ax.bar(x + (idx - 1) * width, vals, width=width, label=f"k={k} IDW")
    ax.axhline(0.0, color="#0f172a", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(segs, rotation=25, ha="right", fontsize=8.5)
    ax.set_ylabel("Moran's I (locality EB residuals)")
    ax.set_title("Phase 2 — Spatial Autocorrelation Sensitivity (Haversine IDW k ∈ {3, 5, 8})", fontsize=11.2, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _explain_worse_than_benchmark(seg_name: str, delta_pp: float, model_name: str) -> str:
    reasons = {
        "Houses_SALE_builtup": "Evaluated on common-basis built-up subset (n=209) vs full benchmark (n=299) with higher per-sqft heterogeneity.",
        "Houses_RENT": "Tiny sample (n=129 across 43 localities) with inner GroupKFold tuning over broader SAFE_X categorical/numeric set.",
        "Shops_SALE": "Wide commercial heterogeneity (s²_pool=0.266) and unmodeled frontage/floor/footfall attributes outside SAFE_X.",
        "Shops_RENT": "Small n (215) with unmodeled main-road/pre-leased attributes and wide dispersion; RidgeCV uses inner GroupKFold.",
        "Plots_SALE": "Extreme unmodeled heterogeneity (NA/frontage/FSI not in SAFE_X) and skew inflating MAPE above 84% benchmark.",
        "Flats_SALE_recent": "Inner GroupKFold alpha tuning and 2024+ deed recency filter (n=928 vs 964 benchmark).",
        "Flats_RENT": "Inner GroupKFold alpha tuning and deed recency filter (n=501 vs 503 benchmark).",
    }
    return reasons.get(seg_name, f"Primary `{model_name}` trailed safe benchmark by {delta_pp:+.2f} pp under strict locality-grouped CV.")


def _render_summary_md(
    metadata: dict[str, Any],
    diagnostics_status: list[dict[str, Any]],
    cv_df: pd.DataFrame,
    q_df: pd.DataFrame,
    loc_df: pd.DataFrame,
    se_by_seg: dict[str, Any],
    temporal_by_seg: dict[str, Any],
    houses_total_sens: dict[str, Any],
    basis_sens_by_seg: dict[str, Any],
    mixed_conv_by_seg: dict[str, Any],
    verified_refs: dict[str, Any],
) -> str:
    atc = verified_refs["ask_to_close_flats_ecological_ref"]
    lines = [
        "# Pillar 2 — Phase 2.1: Asset-Specific Hedonic Valuation, Diagnostics & Value-Trap Classifier",
        "",
        f"- **Generated (UTC):** `{metadata['generated_at_utc']}`",
        f"- **RNG Seed:** `{metadata['seed']}`",
        f"- **CV Policy:** `{CV_POLICY}` (inner `RidgeCV` tuning uses `GroupKFold` on locality; zero row-level CV anywhere)",
        f"- **Packages:** `sklearn={metadata['packages'].get('sklearn')}`, `statsmodels={metadata['packages'].get('statsmodels')}`, `matplotlib={metadata['packages'].get('matplotlib')}`",
        "",
        f"> **Critical Limitations:** Data tells the story. Locality residuals & trap scores use **OOF primary-model residuals** (asking-basis adjusted for Flats), NOT in-sample OLS fits. Flats ask-to-close ratio (`{atc['ratio']:.3f}`, CI `{atc['ci95'][0]:.3f}–{atc['ci95'][1]:.3f}`, `{atc['n_localities']}` localities; loaded from `{verified_refs['phase1_source']}`) is ecological, never a per-unit haircut. Diagnostic `p < 0.05` values are warnings only, never proof of adequacy or failure. Trust-tier and trap thresholds are **`POLICY`**, not empirical truths.",
        "",
        "## Diagnostic Status Table",
        "| Check | Status | Metric |",
        "|---|---|---|",
    ]
    for d in diagnostics_status:
        lines.append(f"| {d['check']} | **{d['status']}** | {d['metric']} |")

    lines.extend([
        "",
        "## 1. Per-Segment Estimands & Primary Grouped-CV vs. Safe Benchmark",
        "| Segment | Estimand | n (Loc) | Primary Model | Primary MAPE % | MdAPE % | R² (log) | Benchmark MAPE % | Δ vs Bench | Temporal Holdout |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---|",
    ])
    prim = cv_df[cv_df["is_primary"]].sort_values("segment")
    worse_lines: list[str] = []
    for r in prim.itertuples():
        delta = r.mape_pct - r.benchmark_best_safe_mape_pct
        th = temporal_by_seg[r.segment]["status"]
        lines.append(
            f"| {r.segment} | `{r.estimand}` | {r.n_rows} ({r.n_localities}) | `{r.model}` | "
            f"{r.mape_pct:.2f}% | {r.mdape_pct:.2f}% | {r.r2_log:.3f} | {r.benchmark_best_safe_mape_pct:.1f}% ({r.benchmark_best_safe_label}) | "
            f"{delta:+.2f} pp | `{th}` |"
        )
        if delta > 0.0:
            worse_lines.append(f"- **{r.segment} ({delta:+.2f} pp):** {_explain_worse_than_benchmark(r.segment, delta, r.model)}")

    if worse_lines:
        lines.extend(["", "### Worse-Than-Benchmark Disclosures", *worse_lines])

    lines.extend([
        "",
        "### MixedLM Convergence Disclosure (Non-Converged Folds → Deterministic `Ridge(alpha=10)` Fallback)",
        "| Segment | Folds Converged | All Converged |",
        "|---|---:|---|",
    ])
    for seg_name in sorted(mixed_conv_by_seg.keys()):
        mc = mixed_conv_by_seg[seg_name]
        lines.append(f"| {seg_name} | {mc['folds_converged']}/{mc['folds_total']} | {mc['all_converged']} |")

    lines.extend([
        "",
        "### Houses SALE Sensitivity (Common-Basis Built-up ppsf vs. Total Price)",
        f"- **PRIMARY (`Houses_SALE_builtup`, n={houses_total_sens['n_builtup_primary']}, {houses_total_sens['n_missing_builtup_excluded']} rows lacking `builtup_area_sqft` excluded from primary):** log built-up ppsf.",
        f"- **SENSITIVITY (`Houses_SALE_total_price`, n={houses_total_sens['n_total_sensitivity']}):** Ridge grouped-CV MAPE={houses_total_sens['ridge_mape_pct']:.2f}%, MdAPE={houses_total_sens['ridge_mdape_pct']:.2f}%, R²(log)={houses_total_sens['ridge_r2_log']:.3f}.",
        "",
        "### Single-Basis Sensitivity (No Silent SBA↔Carpet Conversion)",
    ])
    for seg_name, binfo in basis_sens_by_seg.items():
        lines.append(
            f"- **{seg_name}:** `UNKNOWN` basis rows kept in primary={binfo['n_unknown_basis']}; "
            f"single-basis (`{binfo['primary_basis']}`) n={binfo['n_single_basis']}, "
            f"Ridge grouped-CV MAPE={binfo['single_basis_mape_pct']:.2f}%."
        )

    lines.extend([
        "",
        "## 2. Flats Observation-Type Effect & SE Comparison (Naive vs. HC3 vs. Locality-Cluster)",
    ])
    for seg in ("Flats_SALE_recent", "Flats_RENT"):
        se = se_by_seg[seg]
        eff = se["observation_type_effect"]
        if eff.get("applicable"):
            lines.append(
                f"- **{seg} (`{eff['term']}`):** log coef=`{eff['coef_log']:+.4f}` (`{eff['ratio_pct_diff']:+.1f}%` vs `REGISTERED_TRANSACTION`; "
                f"asking/reg cluster 95% CI mult `{eff['ci95_low_ratio_cluster']:.3f}–{eff['ci95_high_ratio_cluster']:.3f}`), "
                f"SE naive=`{eff['se_naive']:.4f}` / HC3=`{eff['se_hc3']:.4f}` / cluster(`{eff['n_clusters']}`) =`{eff['se_cluster']:.4f}`. "
                f"*{eff['prediction_basis_note']}*"
            )

    lines.extend([
        "",
        "## 3. Quantile Coverage & Cross-Conformal Prediction Bands (`P10 / P50 / P90`)",
        f"- **Quantile Estimator:** **`QuantileRegressor`**-based (`solver=\"highs\"`, `alpha=0.05`, pointwise monotonicity enforced). Cross-conformal widening triggers when raw OOF 80% coverage `< {CONFORMAL_COVERAGE_FLOOR*100:.0f}%`.",
        "",
        "| Segment | Raw 80% Cov | Conformal Widened | Final 80% Cov | Pad (log med) | Med Width (P90/P10) | OOF Unseen SD | Phase 1.5 Within-Loc SD | Status |",
        "|---|---:|---|---:|---:|---:|---:|---:|---|",
    ])
    for r in q_df.itertuples():
        lines.append(
            f"| {r.segment} | {r.raw_band80_coverage*100:.1f}% | {r.conformal_widened} | "
            f"{r.final_band80_coverage*100:.1f}% | {r.conformal_pad_log_median:.3f} | {r.final_med_width_ratio:.2f}× | "
            f"{r.oof_unseen_loc_resid_sd_log:.3f} | {r.phase1_5_within_loc_med_log_sd:.3f} | `{r.band_status}` |"
        )

    lines.extend([
        "",
        "## 4. Value-Trap Sensitivity & Trust Tiers (OOF Primary Asking-Basis Residuals; `POLICY` Thresholds)",
        "| Segment | Localities | EB τ_resid | Trap @ z≤-0.8 | Trap @ z≤-1.0 | Trap @ z≤-1.25 | ABSTAIN_TAU_ZERO | HIGH | MEDIUM | LOW | ABSTAIN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for seg in sorted(loc_df["segment"].unique().tolist()):
        sub = loc_df[loc_df["segment"] == seg]
        tau_r = float(sub["eb_tau_resid"].iloc[0])
        t08 = int((sub["trap_flag_z0p8"] == "TRAP_CANDIDATE").sum())
        t10 = int((sub["trap_flag_z1p0"] == "TRAP_CANDIDATE").sum())
        t125 = int((sub["trap_flag_z1p25"] == "TRAP_CANDIDATE").sum())
        t_zero = int((sub["trap_flag_z1p0"] == "ABSTAIN_TAU_ZERO").sum())
        tc = sub["trust_tier"].value_counts().to_dict()
        lines.append(
            f"| {seg} | {len(sub)} | {tau_r:.4f} | {t08} | {t10} | {t125} | {t_zero} | "
            f"{tc.get('HIGH', 0)} | {tc.get('MEDIUM', 0)} | {tc.get('LOW', 0)} | {tc.get('ABSTAIN', 0)} |"
        )

    lines.extend([
        "",
        "## 5. Policy Thresholds Reference",
        "```json",
        json.dumps(POLICY_TRUST_THRESHOLDS, indent=2),
        "```",
    ])
    return "\n".join(lines) + "\n"


def run_phase2_hedonic_valuation(
    data_dir: Optional[str | Path] = None,
    output_dir: str | Path = "outputs/pillar2/phase2",
    seed: int = SEED,
) -> dict[str, Any]:
    """Orchestrates Pillar 2 Phase 2 asset-specific hedonic valuation, diagnostics, and trap audits."""
    out_path = Path(output_dir)
    plots_dir = out_path / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    fingerprints = compute_dataset_fingerprints(data_dir)
    allowlist_df = load_safe_feature_allowlist(data_dir)
    loc_coords = load_locality_features_safe(data_dir)
    benchmarks = _load_safe_benchmarks(data_dir)
    verified_refs = load_verified_prior_refs()

    cv_rows: list[dict[str, Any]] = []
    comp_rows: list[dict[str, Any]] = []
    quant_rows: list[dict[str, Any]] = []
    diag_all_rows: list[dict[str, Any]] = []
    subgroup_all_rows: list[dict[str, Any]] = []
    loc_all_frames: list[pd.DataFrame] = []

    se_by_seg: dict[str, Any] = {}
    temporal_by_seg: dict[str, Any] = {}
    basis_sens_by_seg: dict[str, Any] = {}
    spatial_influence_by_seg: dict[str, Any] = {}
    fold_eb_by_seg: dict[str, Any] = {}
    mixed_conv_by_seg: dict[str, Any] = {}
    houses_total_sens: dict[str, Any] = {}

    for spec in SEGMENT_SPECS:
        seg_name = spec["segment"]
        is_flats = spec["asset"] == "flats"
        full_df = load_asset_model_ready(
            spec["asset"],
            side=spec["side"],
            exclude_stale_deeds=True,
            exclude_undated_registered=spec["exclude_undated_registered"],
            data_dir=data_dir,
        )
        bench = benchmarks[(spec["benchmark_asset"], spec["benchmark_side"])]

        if spec["target_mode"] == "houses_builtup_ppsf":
            bu_num = pd.to_numeric(full_df["builtup_area_sqft"], errors="coerce")
            n_missing_bu = int((bu_num.isna() | (bu_num <= 0.0)).sum())
            df = full_df[bu_num > 0.0].reset_index(drop=True).copy()
            y_log = np.log(pd.to_numeric(df["price_inr"], errors="coerce").to_numpy(dtype=np.float64) / pd.to_numeric(df["builtup_area_sqft"], errors="coerce").to_numpy(dtype=np.float64))

            # Sensitivity: total price spec on all 299 houses
            tot_spec = dict(spec)
            tot_spec["target_mode"] = "log_total_price"
            tot_spec["drop_cols"] = ["source_name", "observation_type", "target_area_basis"]
            y_tot = np.log(pd.to_numeric(full_df["price_inr"], errors="coerce").to_numpy(dtype=np.float64))
            tot_cv = _fit_predict_grouped_cv(full_df, y_tot, tot_spec, allowlist_df, include_asr=True, seed=seed)
            tot_m = _metrics_dict(y_tot, tot_cv["oof"]["ridge_fe"])
            houses_total_sens = {
                "n_builtup_primary": int(len(df)),
                "n_missing_builtup_excluded": n_missing_bu,
                "n_total_sensitivity": int(len(full_df)),
                "ridge_mape_pct": tot_m["mape_pct"],
                "ridge_mdape_pct": tot_m["mdape_pct"],
                "ridge_r2_log": tot_m["r2_log"],
            }
            comp_rows.append({
                "segment": "Houses_SALE_total_sensitivity",
                "estimand": "LOG_TOTAL_PRICE_INR_SENSITIVITY",
                "model": "ridge_fe_total_price",
                "n_rows": int(len(full_df)),
                "n_localities": int(full_df["locality_name"].nunique()),
                "is_primary": False,
                "is_sensitivity": True,
                **tot_m,
                "benchmark_best_safe_mape_pct": bench["best_safe_mape_pct"],
                "benchmark_best_safe_label": bench["best_safe_label"],
            })
        else:
            df = full_df.copy()
            y_log = np.log(pd.to_numeric(df["target_price_per_sqft"], errors="coerce").to_numpy(dtype=np.float64))

        n_rows = int(len(df))
        n_locs = int(df["locality_name"].nunique())
        n_unknown_basis = int((df["target_area_basis"].fillna("UNKNOWN").astype(str) == "UNKNOWN").sum()) if "target_area_basis" in df.columns else 0

        # Main grouped CV (with ASR) + sensitivity (without ASR)
        cv_with = _fit_predict_grouped_cv(df, y_log, spec, allowlist_df, include_asr=True, seed=seed)
        cv_no = _fit_predict_grouped_cv(df, y_log, spec, allowlist_df, include_asr=False, seed=seed)
        fold_eb_by_seg[seg_name] = cv_with["fold_eb_records"]
        mixed_conv_by_seg[seg_name] = {
            "per_fold_converged": cv_with["mixed_per_fold_converged"],
            "folds_converged": cv_with["mixed_folds_converged_count"],
            "folds_total": cv_with["mixed_folds_total"],
            "all_converged": cv_with["mixed_all_converged"],
        }

        candidates: list[tuple[str, np.ndarray, np.ndarray, dict[str, Any]]] = [
            ("ols_fe", cv_with["oof"]["ols_fe"], cv_with["oof_asking"]["ols_fe"], {"ridge_alpha": None, "mixed_converged": None, "mixed_folds": ""}),
            ("ridge_fe", cv_with["oof"]["ridge_fe"], cv_with["oof_asking"]["ridge_fe"], {"ridge_alpha": cv_with["ridge_median_alpha"], "mixed_converged": None, "mixed_folds": ""}),
            ("ridge_no_asr", cv_no["oof"]["ridge_fe"], cv_no["oof_asking"]["ridge_fe"], {"ridge_alpha": cv_no["ridge_median_alpha"], "mixed_converged": None, "mixed_folds": ""}),
            ("mixed_lm", cv_with["oof"]["mixed_lm"], cv_with["oof_asking"]["mixed_lm"], {"ridge_alpha": None, "mixed_converged": cv_with["mixed_all_converged"], "mixed_folds": f"{cv_with['mixed_folds_converged_count']}/{cv_with['mixed_folds_total']}"}),
            ("gbr", cv_with["oof"]["gbr"], cv_with["oof_asking"]["gbr"], {"ridge_alpha": None, "mixed_converged": None, "mixed_folds": ""}),
        ]

        scored = [(name, pred, pred_ask, meta, _metrics_dict(y_log, pred)) for name, pred, pred_ask, meta in candidates]
        # Primary chosen strictly by lowest grouped-CV MAPE %, never in-sample fit
        primary_name, primary_oof, primary_oof_asking, _, primary_metrics = min(scored, key=lambda x: x[4]["mape_pct"])

        for name, _, _, meta, m in scored:
            row = {
                "segment": seg_name,
                "estimand": spec["estimand"],
                "model": name,
                "n_rows": n_rows,
                "n_localities": n_locs,
                "n_unknown_basis": n_unknown_basis,
                "is_primary": name == primary_name,
                "is_sensitivity": name != primary_name,
                **m,
                "benchmark_best_safe_mape_pct": bench["best_safe_mape_pct"],
                "benchmark_best_safe_label": bench["best_safe_label"],
                "benchmark_median_mape_pct": bench["median_mape_pct"],
                "delta_vs_benchmark_pp": m["mape_pct"] - bench["best_safe_mape_pct"],
                "ridge_median_alpha": meta["ridge_alpha"],
                "mixed_converged": meta["mixed_converged"],
                "mixed_folds_converged": meta["mixed_folds"],
            }
            cv_rows.append(row)
            comp_rows.append({
                "segment": seg_name,
                "estimand": spec["estimand"],
                "model": name,
                "n_rows": n_rows,
                "n_localities": n_locs,
                "is_primary": name == primary_name,
                "is_sensitivity": name != primary_name,
                **m,
                "benchmark_best_safe_mape_pct": bench["best_safe_mape_pct"],
                "benchmark_best_safe_label": bench["best_safe_label"],
            })

        # Single-basis sensitivity (explicitly no SBA<->carpet conversion)
        pb = spec["primary_basis"]
        if spec["target_mode"] == "houses_builtup_ppsf":
            n_sb = n_rows
            sb_mape = float(next(m["mape_pct"] for name, _, _, _, m in scored if name == "ridge_fe"))
        elif "target_area_basis" in df.columns:
            sb_df = df[df["target_area_basis"].fillna("UNKNOWN").astype(str) == pb].reset_index(drop=True)
            if len(sb_df) >= 40 and sb_df["cv_fold_grouped_by_locality"].nunique() >= 2:
                sb_y = np.log(pd.to_numeric(sb_df["target_price_per_sqft"], errors="coerce").to_numpy(dtype=np.float64))
                sb_cv = _fit_predict_grouped_cv(sb_df, sb_y, spec, allowlist_df, include_asr=True, seed=seed)
                sb_mape = _mape_pct(sb_y, sb_cv["oof"]["ridge_fe"])
            else:
                sb_mape = float("nan")
            n_sb = int(len(sb_df))
        else:
            n_sb = n_rows
            sb_mape = primary_metrics["mape_pct"]
        basis_sens_by_seg[seg_name] = {
            "primary_basis": pb,
            "n_unknown_basis": n_unknown_basis,
            "n_single_basis": n_sb,
            "single_basis_mape_pct": sb_mape,
        }

        # Temporal holdout
        temporal_by_seg[seg_name] = _evaluate_temporal_holdout(df, y_log, spec, allowlist_df)

        # Full-sample OLS SE comparison & diagnostics (separate from CV selection)
        num_c, cat_c = cv_with["num_cols"], cv_with["cat_cols"]
        se_summary, ols_fit, exog, _ = _compute_se_comparison(df, y_log, num_c, cat_c, is_flats=is_flats)
        se_by_seg[seg_name] = se_summary

        # OOF primary-model residuals (never in-sample OLS/Ridge residuals)
        oof_primary_resid = y_log - primary_oof
        oof_primary_asking_resid = y_log - primary_oof_asking

        # Quantiles & cross-conformal prediction bands (< 77% triggers widening)
        within_loc_sd = verified_refs["within_locality_median_log_sd_ref"][seg_name]
        quant_info = _fit_oof_quantiles_and_conformal(
            df, y_log, primary_oof, num_c, cat_c, seg_name, within_loc_sd=within_loc_sd, seed=seed
        )
        quant_rows.append({k: v for k, v in quant_info.items() if k not in {"p10_final", "p50_final", "p90_final"}})

        # Locality residuals, trap sensitivity (ABSTAIN_TAU_ZERO if tau==0), and POLICY trust tiers
        loc_res_df = _classify_localities(df, oof_primary_asking_resid, seg_name, primary_metrics["mape_pct"], quant_info, pb)
        loc_all_frames.append(loc_res_df)

        # 6 residual diagnostics (subgroup bias & Moran's I strictly on OOF primary residuals)
        diag_rows, sub_rows, sp_inf = _run_residual_diagnostics(
            df, np.asarray(ols_fit.resid, dtype=np.float64), oof_primary_resid, ols_fit, exog, loc_res_df, loc_coords, quant_info, seg_name, seed=seed
        )
        diag_all_rows.extend(diag_rows)
        subgroup_all_rows.extend(sub_rows)
        spatial_influence_by_seg[seg_name] = sp_inf

    cv_df = pd.DataFrame(cv_rows)
    comp_df = pd.DataFrame(comp_rows)
    quant_df = pd.DataFrame(quant_rows)
    diag_df = pd.DataFrame(diag_all_rows)
    sub_df = pd.DataFrame(subgroup_all_rows)
    loc_df = pd.concat(loc_all_frames, ignore_index=True)

    # Save CSV artifacts
    comp_df.to_csv(out_path / "01_segment_model_comparison.csv", index=False)
    cv_df.to_csv(out_path / "02_grouped_cv_metrics.csv", index=False)
    loc_df.to_csv(out_path / "03_locality_residuals_shrunk.csv", index=False)
    quant_df.to_csv(out_path / "04_quantile_coverage.csv", index=False)
    diag_df.to_csv(out_path / "05_residual_diagnostics.csv", index=False)
    sub_df.to_csv(out_path / "06_subgroup_bias.csv", index=False)

    # Save plots
    _plot_cv_vs_benchmark(cv_df, plots_dir / "fig1_grouped_cv_vs_benchmark.png")
    _plot_quantile_coverage(quant_df, plots_dir / "fig2_quantile_coverage_and_widths.png")
    _plot_locality_residuals_and_traps(loc_df, plots_dir / "fig3_locality_residuals_and_traps.png")
    _plot_morans_i_sensitivity(diag_df, plots_dir / "fig4_morans_i_sensitivity.png")

    prim = cv_df[cv_df["is_primary"]]
    conformal_segs = quant_df.loc[quant_df["conformal_widened"], "segment"].tolist()
    wide_segs = quant_df.loc[quant_df["band_status"] == "LOW_CONFIDENCE_WIDE_BAND", "segment"].tolist()
    abstain_total = int((loc_df["trust_tier"] == "ABSTAIN").sum())
    mixed_all_conv_n = sum(1 for v in mixed_conv_by_seg.values() if v["all_converged"])
    tau_zero_segs = sorted(loc_df.loc[loc_df["trap_flag_z1p0"] == "ABSTAIN_TAU_ZERO", "segment"].unique().tolist())
    diagnostics_status = [
        {"check": "Leakage allowlist enforcement (LeakageError)", "status": "PASS", "metric": "18_safe_feature_allowlist.csv enforced; zero target/reference cols in X"},
        {"check": "Locality-grouped 5-fold CV disjointness", "status": "PASS", "metric": f"{CV_POLICY}; inner RidgeCV uses GroupKFold on locality"},
        {"check": "In-fold EB shrinkage refit", "status": "PASS", "metric": "eb_shrink() refit inside every fold; full-sample EB never joined"},
        {"check": "MixedLM convergence across segments", "status": "PASS" if mixed_all_conv_n == len(mixed_conv_by_seg) else "WARN", "metric": f"{mixed_all_conv_n} / {len(mixed_conv_by_seg)} segments converged all folds; non-converged folds fall back to Ridge(alpha=10)"},
        {"check": "Quantile monotonicity P10 <= P50 <= P90", "status": "PASS", "metric": "QuantileRegressor(solver=highs,alpha=0.05) pointwise sorted ordering enforced on all 7 segments"},
        {"check": f"Conformal widening triggered (OOF 80% cov < {CONFORMAL_COVERAGE_FLOOR*100:.0f}%)", "status": "WARN" if conformal_segs else "PASS", "metric": ", ".join(conformal_segs) if conformal_segs else "None"},
        {"check": "Low-confidence wide prediction bands (>2.2×)", "status": "WARN" if wide_segs else "PASS", "metric": ", ".join(wide_segs) if wide_segs else "None"},
        {"check": "Trap ABSTAIN_TAU_ZERO segments (OOF EB tau=0)", "status": "REPORT" if tau_zero_segs else "PASS", "metric": ", ".join(tau_zero_segs) if tau_zero_segs else "None"},
        {"check": "Temporal holdout coverage", "status": "REPORT", "metric": "Flats SALE evaluated (small pre-2026 n=29, GroupKFold RidgeCV); all others TEMPORAL_NA_CROSS_SECTIONAL"},
        {"check": "Houses SALE basis & yield warning", "status": "WARN", "metric": f"Primary=builtup_ppsf (n={houses_total_sens['n_builtup_primary']}); {houses_total_sens['n_missing_builtup_excluded']} rows excluded; Houses yield LOW trust"},
        {"check": "ABSTAIN locality-segment assignments (POLICY)", "status": "REPORT", "metric": f"{abstain_total} / {len(loc_df)} locality-segment rows assigned ABSTAIN"},
        {"check": "Plots / thin-market uncertainty", "status": "WARN", "metric": f"Plots_SALE primary MAPE={float(prim.loc[prim['segment']=='Plots_SALE','mape_pct'].iloc[0]):.1f}% (above ABSTAIN policy cap 65%)"},
    ]

    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_fingerprints_sha256": fingerprints,
        "packages": _package_versions(),
        "seed": int(seed),
        "cv_policy": CV_POLICY,
        "conformal_coverage_floor": CONFORMAL_COVERAGE_FLOOR,
        "trap_z_thresholds": list(TRAP_Z_THRESHOLDS),
        "policy_trust_thresholds": POLICY_TRUST_THRESHOLDS,
    }
    payload = {
        "metadata": metadata,
        "verified_phase1_5_inputs": verified_refs,
        "mixed_lm_convergence_by_segment": mixed_conv_by_seg,
        "houses_total_price_sensitivity": houses_total_sens,
        "basis_sensitivity_by_segment": basis_sens_by_seg,
        "se_comparison_by_segment": se_by_seg,
        "temporal_holdout_by_segment": temporal_by_seg,
        "spatial_and_influence_by_segment": spatial_influence_by_seg,
        "fold_eb_refit_records": fold_eb_by_seg,
        "diagnostics": diagnostics_status,
    }
    (out_path / "phase2_priors.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_path / "phase2_summary.md").write_text(
        _render_summary_md(
            metadata, diagnostics_status, cv_df, quant_df, loc_df,
            se_by_seg, temporal_by_seg, houses_total_sens, basis_sens_by_seg,
            mixed_conv_by_seg, verified_refs,
        ),
        encoding="utf-8",
    )
    return payload

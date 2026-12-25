from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Optional

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]

REQUIRED_FINAL_FILES: dict[str, str] = {
    "locality_features": "01_locality_features_model_safe.csv",
    "market_summary": "08_locality_market_summary.csv",
    "macro_quarterly": "09_macro_quarterly_clean.csv",
    "flats": "10_flats_model_ready_ONLY.csv",
    "shops": "11_shops_model_ready_ONLY.csv",
    "houses": "12_houses_model_ready_ONLY.csv",
    "plots": "13_plots_model_ready_ONLY.csv",
    "safe_allowlist": "18_safe_feature_allowlist.csv",
}

ASSET_FILE_KEYS: dict[str, str] = {
    "flats": "flats",
    "shops": "shops",
    "houses": "houses",
    "plots": "plots",
}

MAHARERA_CONSISTENCY_COLS: tuple[str, ...] = (
    "maharera_total_projects",
    "maharera_completed_projects",
    "maharera_ongoing_projects",
    "maharera_lapsed_or_abeyance_projects",
    "maharera_extended_projects_count",
    "median_reported_delay_months",
    "median_reported_delay_months_for_simulation",
)


def _normalize_pincode(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(6)
    )


def resolve_final_dataset_dir(data_dir: Optional[str | Path] = None) -> Path:
    """Resolves the read-only directory containing cleaned Pune final datasets."""
    if data_dir is not None:
        resolved = Path(data_dir)
        if not resolved.exists():
            raise FileNotFoundError(f"Specified final dataset directory does not exist: {resolved}")
        return resolved

    candidates = [
        REPO_ROOT / "pune-final-datasets",
        REPO_ROOT / "data" / "pune-final-datasets",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Could not locate 'pune-final-datasets' at repository root or under 'data/pune-final-datasets'."
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_dataset_fingerprints(data_dir: Optional[str | Path] = None) -> dict[str, str]:
    """Returns SHA-256 hex digests for every required Phase 1 CSV file."""
    base = resolve_final_dataset_dir(data_dir)
    fingerprints: dict[str, str] = {}
    for _, filename in REQUIRED_FINAL_FILES.items():
        fpath = base / filename
        if not fpath.exists():
            raise FileNotFoundError(f"Required dataset file missing: {fpath}")
        fingerprints[filename] = _sha256_file(fpath)
    return fingerprints


def load_locality_features_safe(data_dir: Optional[str | Path] = None) -> pd.DataFrame:
    """Loads 01_locality_features_model_safe.csv as read-only input with normalized 6-digit pincodes."""
    path = resolve_final_dataset_dir(data_dir) / REQUIRED_FINAL_FILES["locality_features"]
    df = pd.read_csv(path, low_memory=False)
    df["pincode"] = _normalize_pincode(df["pincode"])
    return df


def deduplicate_maharera_by_pincode(loc_df: pd.DataFrame) -> pd.DataFrame:
    """
    Deduplicates locality rows to one record per unique pincode after asserting that
    all MahaRERA count and delay fields agree identically across rows sharing a pincode.
    Raises ValueError on any mismatch rather than silently dropping conflicting duplicates.
    """
    required_cols = ("pincode", *MAHARERA_CONSISTENCY_COLS)
    missing = [col for col in required_cols if col not in loc_df.columns]
    if missing:
        raise ValueError(f"Missing required MahaRERA columns for deduplication: {missing}")

    working = loc_df.copy()
    working["pincode"] = _normalize_pincode(working["pincode"])

    conflicts: list[str] = []
    for pincode, group in working.groupby("pincode", sort=True):
        if len(group) <= 1:
            continue
        for col in MAHARERA_CONSISTENCY_COLS:
            # dropna=False treats all-NaN cleanly as identical while flagging NaN vs value conflicts
            uniques = group[col].drop_duplicates()
            if len(uniques) > 1:
                conflicts.append(f"pincode={pincode}, column={col}, values={uniques.tolist()}")

    if conflicts:
        detail = "; ".join(conflicts)
        raise ValueError(f"MahaRERA pincode consistency check failed before deduplication: {detail}")

    return (
        working.sort_values(["pincode", "locality_name"] if "locality_name" in working.columns else ["pincode"])
        .drop_duplicates(subset=["pincode"], keep="first")
        .reset_index(drop=True)
    )


def load_market_summary_reference(data_dir: Optional[str | Path] = None) -> pd.DataFrame:
    """
    Loads 08_locality_market_summary.csv for descriptive analysis and yield-shrinkage audits ONLY.
    Contains REFERENCE_LEAKAGE aggregate columns and must never be fed as ML features.
    """
    path = resolve_final_dataset_dir(data_dir) / REQUIRED_FINAL_FILES["market_summary"]
    df = pd.read_csv(path, low_memory=False)
    df["pincode"] = _normalize_pincode(df["pincode"])
    return df


def load_macro_quarterly(data_dir: Optional[str | Path] = None) -> pd.DataFrame:
    """Loads 09_macro_quarterly_clean.csv sorted chronologically by quarter_start_date."""
    path = resolve_final_dataset_dir(data_dir) / REQUIRED_FINAL_FILES["macro_quarterly"]
    df = pd.read_csv(path, low_memory=False)
    if "quarter_start_date" in df.columns:
        df = df.sort_values("quarter_start_date").reset_index(drop=True)
    return df


def classify_deed_recency(df: pd.DataFrame) -> pd.Series:
    """
    Classifies every row into an explicit deed-recency category without relying on
    naive `~is_stale_deed.fillna(False)` semantics:
      - STALE_DEED: is_stale_deed is True, or registered deed with transaction_year < 2024
      - UNDATED_REGISTERED_DEED: REGISTERED_TRANSACTION with missing transaction_year
      - VERIFIED_RECENT_DEED: REGISTERED_TRANSACTION with transaction_year >= 2024
      - ACTIVE_LISTING: all non-registered rows (e.g., VERIFIED_LISTING)
    """
    n = len(df)
    if n == 0:
        return pd.Series([], index=df.index, dtype="object", name="deed_recency_status")

    obs_type = (
        df["observation_type"].fillna("").astype(str).str.strip().str.upper()
        if "observation_type" in df.columns
        else pd.Series([""] * n, index=df.index)
    )
    tx_year = (
        pd.to_numeric(df["transaction_year"], errors="coerce")
        if "transaction_year" in df.columns
        else pd.Series([float("nan")] * n, index=df.index)
    )
    if "is_stale_deed" in df.columns:
        raw_stale = df["is_stale_deed"]
        is_stale_flag = raw_stale.map(
            lambda v: True if (v is True or str(v).strip().lower() in {"true", "1", "yes"}) else False
        ).astype(bool)
    else:
        is_stale_flag = pd.Series([False] * n, index=df.index)

    is_registered = obs_type == "REGISTERED_TRANSACTION"
    stale_mask = is_stale_flag | (is_registered & tx_year.notna() & (tx_year < 2024))
    undated_reg_mask = (~stale_mask) & is_registered & tx_year.isna()
    recent_reg_mask = (~stale_mask) & is_registered & (tx_year >= 2024)

    status = pd.Series("ACTIVE_LISTING", index=df.index, dtype="object", name="deed_recency_status")
    status.loc[recent_reg_mask] = "VERIFIED_RECENT_DEED"
    status.loc[undated_reg_mask] = "UNDATED_REGISTERED_DEED"
    status.loc[stale_mask] = "STALE_DEED"
    return status


def load_asset_model_ready(
    asset: str,
    side: Optional[str] = None,
    exclude_stale_deeds: bool = True,
    exclude_undated_registered: bool = True,
    data_dir: Optional[str | Path] = None,
) -> pd.DataFrame:
    """
    Loads a read-only model-ready asset CSV (`flats`, `shops`, `houses`, or `plots`),
    attaches `deed_recency_status`, and optionally filters side and registered deed recency.
    Active listings are never dropped for missing deed dates.
    """
    asset_key = asset.strip().lower()
    if asset_key not in ASSET_FILE_KEYS:
        raise ValueError(f"Unsupported asset '{asset}'. Expected one of: {sorted(ASSET_FILE_KEYS.keys())}")

    path = resolve_final_dataset_dir(data_dir) / REQUIRED_FINAL_FILES[ASSET_FILE_KEYS[asset_key]]
    df = pd.read_csv(path, low_memory=False)
    df["pincode"] = _normalize_pincode(df["pincode"])
    df["deed_recency_status"] = classify_deed_recency(df)

    if side is not None:
        side_norm = side.strip().upper()
        df = df[df["record_side"].astype(str).str.strip().str.upper() == side_norm]

    if exclude_stale_deeds:
        df = df[df["deed_recency_status"] != "STALE_DEED"]

    if exclude_undated_registered:
        df = df[df["deed_recency_status"] != "UNDATED_REGISTERED_DEED"]

    return df.reset_index(drop=True)


def load_safe_feature_allowlist(data_dir: Optional[str | Path] = None) -> pd.DataFrame:
    """Loads 18_safe_feature_allowlist.csv documenting SAFE_X / TARGET / FILTER / SPLIT_ONLY roles."""
    path = resolve_final_dataset_dir(data_dir) / REQUIRED_FINAL_FILES["safe_allowlist"]
    return pd.read_csv(path, low_memory=False)


def validate_phase1_inputs(data_dir: Optional[str | Path] = None) -> dict[str, Any]:
    """Validates presence, schemas, missingness summaries, and MahaRERA pincode consistency."""
    base = resolve_final_dataset_dir(data_dir)
    fingerprints = compute_dataset_fingerprints(base)

    loc_df = load_locality_features_safe(base)
    dedup_loc = deduplicate_maharera_by_pincode(loc_df)
    market_df = load_market_summary_reference(base)
    macro_df = load_macro_quarterly(base)
    allow_df = load_safe_feature_allowlist(base)

    asset_summaries: dict[str, dict[str, Any]] = {}
    for asset_name in ("flats", "shops", "houses", "plots"):
        full_df = load_asset_model_ready(
            asset_name,
            exclude_stale_deeds=False,
            exclude_undated_registered=False,
            data_dir=base,
        )
        asset_summaries[asset_name] = {
            "rows": int(len(full_df)),
            "cols": int(len(full_df.columns)),
            "deed_recency_counts": {str(k): int(v) for k, v in full_df["deed_recency_status"].value_counts().items()},
            "missing_target_price_per_sqft": int(full_df["target_price_per_sqft"].isna().sum()),
            "missing_price_inr": int(full_df["price_inr"].isna().sum()),
        }

    return {
        "dataset_dir": str(base.resolve()),
        "fingerprints_sha256": fingerprints,
        "locality_rows": int(len(loc_df)),
        "unique_pincodes": int(len(dedup_loc)),
        "shared_pincodes": sorted(loc_df.loc[loc_df.duplicated("pincode", keep=False), "pincode"].unique().tolist()),
        "market_summary_rows": int(len(market_df)),
        "macro_quarterly_rows": int(len(macro_df)),
        "safe_allowlist_rows": int(len(allow_df)),
        "asset_summaries": asset_summaries,
        "macro_missing_counts": {
            col: int(macro_df[col].isna().sum())
            for col in [
                "nhb_pune_hpi_assessment_yoy_pct",
                "nhb_pcmc_hpi_assessment_yoy_pct",
                "nhb_chakan_hpi_assessment_yoy_pct",
                "rbi_pune_hpi_yoy_pct",
                "rbi_repo_rate_pct",
                "sbi_base_home_loan_rate_pct",
            ]
            if col in macro_df.columns
        },
        "maharera_pincode_consistency": "PASS",
    }

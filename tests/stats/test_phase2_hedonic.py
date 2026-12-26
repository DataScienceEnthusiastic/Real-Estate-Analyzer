from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.stats.data_loader_v2 import load_asset_model_ready, load_safe_feature_allowlist
from src.stats.phase1_5_calibration_priors import eb_shrink
from src.stats.phase2_hedonic_valuation import (
    CONFORMAL_COVERAGE_FLOOR,
    CV_POLICY,
    LeakageError,
    POLICY_TRUST_THRESHOLDS,
    SEGMENT_SPECS,
    assert_folds_locality_disjoint,
    assert_no_leakage,
    assign_trust_tier,
    compute_morans_i_idw,
    enforce_quantile_monotonicity,
    load_verified_prior_refs,
    run_phase2_hedonic_valuation,
)


def test_leakage_guard_raises_on_forbidden_and_unlisted_cols() -> None:
    allow = load_safe_feature_allowlist()
    for bad_col in (
        "target_price_per_sqft",
        "log_target_price_per_sqft",
        "market_to_asr_ratio",
        "price_inr",
        "cv_fold_grouped_by_locality",
        "na_order_status",
        "gross_yield_pct_preleased",
        "locality_median_price",
    ):
        with pytest.raises(LeakageError):
            assert_no_leakage(["log_area_sqft", bad_col], "10_flats_model_ready_ONLY.csv", allow)

    with pytest.raises(LeakageError):
        assert_no_leakage(["nonexistent_custom_col"], "10_flats_model_ready_ONLY.csv", allow)

    # Known SAFE_X columns pass cleanly
    assert_no_leakage(["log_area_sqft", "pune_zone", "asr_relevant_missing"], "10_flats_model_ready_ONLY.csv", allow)


def test_grouped_cv_locality_disjointness_enforced() -> None:
    leaky_df = pd.DataFrame({
        "locality_name": ["Aundh", "Aundh", "Kothrud"],
        "cv_fold_grouped_by_locality": [0, 1, 0],
    })
    with pytest.raises(ValueError, match="locality leakage"):
        assert_folds_locality_disjoint(leaky_df)

    clean_df = pd.DataFrame({
        "locality_name": ["Aundh", "Aundh", "Kothrud"],
        "cv_fold_grouped_by_locality": [0, 0, 1],
    })
    assert_folds_locality_disjoint(clean_df)

    for spec in SEGMENT_SPECS:
        df = load_asset_model_ready(
            spec["asset"],
            side=spec["side"],
            exclude_stale_deeds=True,
            exclude_undated_registered=spec["exclude_undated_registered"],
        )
        assert_folds_locality_disjoint(df)


def test_eb_refit_in_fold_unaffected_by_test_fold_permutation() -> None:
    rng = np.random.default_rng(7)
    train_df = pd.DataFrame({
        "locality_name": np.repeat(["L1", "L2", "L3", "L4"], 8),
        "val": np.exp(rng.normal(9.0, 0.25, size=32)),
    })
    test_df_a = pd.DataFrame({
        "locality_name": ["UNSEEN_1", "UNSEEN_2", "L1"],
        "val": [1.0, 100.0, 50000.0],
    })
    test_df_b = pd.DataFrame({
        "locality_name": ["L1", "UNSEEN_2", "UNSEEN_1"],
        "val": [9999999.0, 0.01, 12345.0],
    })

    params_a, out_a = eb_shrink(train_df, "locality_name", "val", query_df=test_df_a, log_transform=True)
    params_b, out_b = eb_shrink(train_df, "locality_name", "val", query_df=test_df_b, log_transform=True)

    assert params_a["tau_dl"] == pytest.approx(params_b["tau_dl"], abs=1e-12)
    assert params_a["s2_pool"] == pytest.approx(params_b["s2_pool"], abs=1e-12)
    assert params_a["mu_re"] == pytest.approx(params_b["mu_re"], abs=1e-12)

    map_a = out_a.set_index("locality_name")["eb_shrunk_mean"].to_dict()
    map_b = out_b.set_index("locality_name")["eb_shrunk_mean"].to_dict()
    for key in map_a:
        assert map_a[key] == pytest.approx(map_b[key], abs=1e-12)


def test_quantile_monotonicity_enforced() -> None:
    p10_raw = np.array([9.5, 8.8, 9.2])
    p50_raw = np.array([9.0, 9.0, 9.1])
    p90_raw = np.array([8.7, 9.4, 9.0])
    p10, p50, p90 = enforce_quantile_monotonicity(p10_raw, p50_raw, p90_raw)
    assert np.all(p10 <= p50)
    assert np.all(p50 <= p90)


def test_synthetic_hedonic_recovery_and_morans_i() -> None:
    rng = np.random.default_rng(123)
    n = 200
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    y = 9.0 + 0.35 * x1 - 0.20 * x2 + rng.normal(0.0, 0.05, size=n)
    X = np.column_stack([np.ones(n), x1, x2])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    assert beta[0] == pytest.approx(9.0, abs=0.03)
    assert beta[1] == pytest.approx(0.35, abs=0.03)
    assert beta[2] == pytest.approx(-0.20, abs=0.03)

    # Spatial clustering test: east-west gradient must yield strong positive Moran's I
    lats = np.linspace(18.45, 18.65, 30)
    lons = np.linspace(73.75, 73.95, 30)
    vals = lats * 10.0 + rng.normal(0.0, 0.05, size=30)
    m_pos = compute_morans_i_idw(vals, lats, lons, k=5, n_perm=199, seed=42)
    assert m_pos["morans_i"] > 0.3
    assert m_pos["p_perm"] < 0.05

    m_const = compute_morans_i_idw(np.ones(30), lats, lons, k=5, n_perm=99, seed=42)
    assert m_const["morans_i"] == 0.0


def test_abstain_and_trust_tier_policy_logic() -> None:
    t, r = assign_trust_tier(cv_mape_pct=84.1, n_local=20, weak_evidence_count=0)
    assert t == "ABSTAIN" and "HIGH_CV_ERROR" in r

    t, r = assign_trust_tier(cv_mape_pct=20.0, n_local=2, weak_evidence_count=0)
    assert t == "ABSTAIN" and "TINY_N_2" in r

    t, r = assign_trust_tier(cv_mape_pct=20.0, n_local=10, weak_evidence_count=0, unsanctioned_plot=True)
    assert t == "ABSTAIN" and "UNSANCTIONED" in r

    t, r = assign_trust_tier(cv_mape_pct=20.0, n_local=4, weak_evidence_count=1, missing_asr=True)
    assert t == "ABSTAIN" and "MISSING_ASR" in r

    t, _ = assign_trust_tier(cv_mape_pct=20.0, n_local=20, weak_evidence_count=0)
    assert t == "HIGH"

    t, _ = assign_trust_tier(cv_mape_pct=28.0, n_local=16, weak_evidence_count=0)
    assert t == "MEDIUM"

    t, _ = assign_trust_tier(cv_mape_pct=45.0, n_local=20, weak_evidence_count=0)
    assert t == "LOW"


def test_verified_prior_refs_loaded_from_source_files() -> None:
    refs = load_verified_prior_refs()
    p15 = json.loads(Path("outputs/pillar2/phase1_5/phase1_5_priors.json").read_text(encoding="utf-8"))
    p1 = json.loads(Path("outputs/pillar2/phase1/phase1_priors.json").read_text(encoding="utf-8"))

    assert refs["within_locality_median_log_sd_ref"]["Flats_SALE_recent"] == p15["within_locality_dispersion"]["Flats_SALE_recent"]["median_log_sd"]
    assert refs["within_locality_median_log_sd_ref"]["Houses_SALE_builtup"] == p15["within_locality_dispersion"]["Houses_SALE_builtup_ppsf"]["median_log_sd"]
    assert refs["eb_tau_ref"]["Flats_SALE_recent"] == p15["eb_variance_decomposition"]["Flats_SALE_recent"]["tau_dl"]
    assert refs["eb_tau_ref"]["Plots_SALE"] == p15["eb_variance_decomposition"]["Plots_SALE"]["tau_dl"]

    atc = p1["priors"]["ask_to_close_and_yield"]["ask_to_close_strict_recent"]
    assert refs["ask_to_close_flats_ecological_ref"]["ratio"] == atc["locality_paired_registered_to_asking_ratio_exp_mean"]
    assert refs["ask_to_close_flats_ecological_ref"]["ci95"] == [atc["exp_mean_ci_low_95"], atc["exp_mean_ci_high_95"]]
    assert refs["ask_to_close_flats_ecological_ref"]["n_localities"] == atc["n_paired_localities"]


def test_run_phase2_smoke_and_output_contract(tmp_path: Path) -> None:
    run_phase2_hedonic_valuation(output_dir=tmp_path, seed=42)
    expected = [
        "01_segment_model_comparison.csv",
        "02_grouped_cv_metrics.csv",
        "03_locality_residuals_shrunk.csv",
        "04_quantile_coverage.csv",
        "05_residual_diagnostics.csv",
        "06_subgroup_bias.csv",
        "phase2_priors.json",
        "phase2_summary.md",
        "plots/fig1_grouped_cv_vs_benchmark.png",
        "plots/fig2_quantile_coverage_and_widths.png",
        "plots/fig3_locality_residuals_and_traps.png",
        "plots/fig4_morans_i_sensitivity.png",
    ]
    for rel in expected:
        p = tmp_path / rel
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty: {rel}"

    loaded = json.loads((tmp_path / "phase2_priors.json").read_text(encoding="utf-8"))
    assert loaded["metadata"]["cv_policy"] == CV_POLICY
    assert loaded["metadata"]["conformal_coverage_floor"] == pytest.approx(CONFORMAL_COVERAGE_FLOOR)
    assert loaded["metadata"]["policy_trust_thresholds"]["label"] == POLICY_TRUST_THRESHOLDS["label"]
    assert "mixed_lm_convergence_by_segment" in loaded
    assert any(d["check"] == "MixedLM convergence across segments" for d in loaded["diagnostics"])
    assert "dataset_fingerprints_sha256" in loaded["metadata"]
    assert loaded["metadata"]["packages"]["sklearn"] != "not_installed"
    assert loaded["metadata"]["packages"]["statsmodels"] != "not_installed"

    cv_df = pd.read_csv(tmp_path / "02_grouped_cv_metrics.csv")
    prim = cv_df[cv_df["is_primary"]]
    assert len(prim) == 7
    assert prim["mape_pct"].notna().all()
    assert "mixed_folds_converged" in cv_df.columns

    q_df = pd.read_csv(tmp_path / "04_quantile_coverage.csv")
    assert len(q_df) == 7
    assert ((q_df["final_band80_coverage"] >= 0.0) & (q_df["final_band80_coverage"] <= 1.0)).all()
    assert q_df["monotonicity_enforced"].all()
    assert (q_df.loc[q_df["raw_band80_coverage"] < CONFORMAL_COVERAGE_FLOOR, "conformal_widened"]).all()

    loc_df = pd.read_csv(tmp_path / "03_locality_residuals_shrunk.csv")
    assert {"trap_flag_z0p8", "trap_flag_z1p0", "trap_flag_z1p25", "trust_tier", "abstain_reason"}.issubset(loc_df.columns)
    assert (loc_df["residual_scope"] == "OOF_PRIMARY_SHRUNK_LOCALITY_ASKING_BASIS").all()
    assert set(loc_df["trust_tier"].unique()).issubset({"HIGH", "MEDIUM", "LOW", "ABSTAIN"})
    tau_zero = loc_df["eb_tau_resid"] <= 1e-12
    if tau_zero.any():
        assert (loc_df.loc[tau_zero, "trap_flag_z1p0"] == "ABSTAIN_TAU_ZERO").all()
        assert loc_df.loc[tau_zero, "z_resid"].isna().all()

    sub_df = pd.read_csv(tmp_path / "06_subgroup_bias.csv")
    assert (sub_df["residual_source"] == "OOF_PRIMARY_MODEL").all()

    diag_df = pd.read_csv(tmp_path / "05_residual_diagnostics.csv")
    assert "bh_fdr_q_value" in diag_df.columns
    assert {"spatial_morans_i_idw_k3", "spatial_morans_i_idw_k5", "spatial_morans_i_idw_k8"}.issubset(set(diag_df["diagnostic"]))

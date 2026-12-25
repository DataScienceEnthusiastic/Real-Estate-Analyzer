from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.assumptions.defaults import _load_yaml_text
from src.stats.data_loader_v2 import deduplicate_maharera_by_pincode, load_locality_features_safe
from src.stats.phase1_dgp_priors import _fit_beta_binomial_mle, _gamma_mle_zero_loc
from src.stats.phase1_5_calibration_priors import (
    CV_LEAKAGE_POLICY,
    K_GRID_POLICY,
    STUDENT_T_DF_CAP,
    _dersimonian_laird_fit,
    _fit_bounded_student_t,
    compute_ar1_neff,
    compute_macro_volatility_methods,
    eb_shrink,
    run_phase1_5_calibration,
)


def test_dl_recovers_known_tau_and_grand_mean() -> None:
    rng = np.random.default_rng(101)
    true_mu = 9.2
    true_tau = 0.25
    g = 80
    group_vars = rng.uniform(0.005, 0.02, size=g)
    theta = rng.normal(true_mu, true_tau, size=g)
    obs = rng.normal(theta, np.sqrt(group_vars))

    fit = _dersimonian_laird_fit(obs, group_vars)
    assert fit["mu_re"] == pytest.approx(true_mu, abs=0.08)
    assert math.sqrt(fit["tau2_dl"]) == pytest.approx(true_tau, abs=0.08)
    assert np.all((fit["weights"] >= 0.0) & (fit["weights"] <= 1.0))


def test_eb_shrink_weights_bounded_monotone_and_fold_safe() -> None:
    rng = np.random.default_rng(202)
    rows = []
    sizes = [3, 8, 20, 60]
    for idx, n in enumerate(sizes):
        vals = rng.normal(9.0 + idx * 0.15, 0.20, size=n)
        for v in vals:
            rows.append({"loc": f"G{n}", "val": float(math.exp(v))})
    train_df = pd.DataFrame(rows)
    query_df = pd.DataFrame({"loc": ["G3", "G8", "G20", "G60", "UNSEEN"]})

    params, out = eb_shrink(train_df, group_col="loc", value_col="val", query_df=query_df, log_transform=True)
    weights = out.set_index("loc")["eb_weight"]
    assert all(0.0 <= w <= 1.0 for w in weights.values)
    assert weights["G3"] < weights["G8"] < weights["G20"] < weights["G60"]

    unseen_row = out.loc[out["loc"] == "UNSEEN"].iloc[0]
    assert unseen_row["seen_in_train"] == False  # noqa: E712
    assert unseen_row["eb_weight"] == 0.0
    assert unseen_row["eb_shrunk_mean"] == pytest.approx(params["mu_re"])


def test_ar1_neff_formulas_exact() -> None:
    res = compute_ar1_neff(n=27, rho=0.80, sigma=2.86)
    expected_n_eff_mean = 27.0 * (0.20 / 1.80)
    assert res["n_eff_mean"] == pytest.approx(expected_n_eff_mean)
    assert res["n_eff_var"] == pytest.approx(27.0 * (1.0 - 0.64) / (1.0 + 0.64))
    assert res["se_rho"] == pytest.approx(math.sqrt((1.0 - 0.64) / 27.0))
    assert res["se_mean_ar_pct"] == pytest.approx(2.86 / math.sqrt(expected_n_eff_mean))
    assert "se_ar" not in res

    zero_rho = compute_ar1_neff(n=20, rho=0.0, sigma=4.0)
    assert zero_rho["n_eff_mean"] == pytest.approx(20.0)
    assert zero_rho["n_eff_var"] == pytest.approx(20.0)
    assert zero_rho["se_rho"] == pytest.approx(math.sqrt(1.0 / 20.0))
    assert zero_rho["se_mean_ar_pct"] == pytest.approx(4.0 / math.sqrt(20.0))


def test_stochastic_calibration_yaml_metadata_and_warnings() -> None:
    yaml_path = Path("data/assumptions/stochastic_calibration.yaml")
    assert yaml_path.exists()
    raw_text = yaml_path.read_text(encoding="utf-8")
    data = _load_yaml_text(raw_text)
    assert isinstance(data, dict)

    required_fields = {"value", "unit", "source", "confidence", "override_allowed", "notes"}
    expected_keys = {
        "appreciation_corridors",
        "locality_to_corridor_mapping",
        "repo_to_sbi_passthrough_first_diff",
        "macro_factor_correlations",
        "rent_escalation_pct",
        "vacancy_months_scaled_beta",
        "exit_discount_scaled_beta",
        "uc_delay_hurdle_proxy",
    }
    assert expected_keys.issubset(data.keys())
    for key, rec in data.items():
        missing = required_fields - set(rec.keys())
        assert not missing, f"{key} missing required fields: {missing}"
        assert rec["confidence"] in {"high", "medium", "low"}

    assert data["uc_delay_hurdle_proxy"]["value"]["scope"] == "PINCODE_AGGREGATE_HURDLE_PROXY_NOT_PROJECT_SURVIVAL_HAZARD"
    assert data["repo_to_sbi_passthrough_first_diff"]["value"]["levels_spec_status"] == "SPURIOUS_NON_STATIONARY_DO_NOT_USE"
    assert data["macro_factor_correlations"]["value"]["prohibited_flag"] == "COVID_REGIME_CONFOUNDED_NEVER_USE"


def test_bounded_student_t_caps_df_at_100() -> None:
    rng = np.random.default_rng(303)
    lx_normal = rng.normal(9.5, 0.25, size=1000)
    res = _fit_bounded_student_t(lx_normal, df_max=STUDENT_T_DF_CAP)
    assert res["df_capped"] <= STUDENT_T_DF_CAP
    if res["capped_at_100"]:
        assert res["student_t_family_note"] == "approx_normal_log_scale"


def test_corridor_mapping_counts_locked() -> None:
    yaml_path = Path("data/assumptions/stochastic_calibration.yaml")
    data = _load_yaml_text(yaml_path.read_text(encoding="utf-8"))
    mapping = data["locality_to_corridor_mapping"]["value"]["mapping"]
    counts = Counter(mapping.values())
    assert len(mapping) == 43
    assert mapping["Hinjewadi"] == "nhb_pune"
    assert counts == {"nhb_pune": 30, "nhb_pcmc": 12, "nhb_chakan": 1}

    notes_text = data["locality_to_corridor_mapping"]["value"]["sensitivity_note"] + " " + data["locality_to_corridor_mapping"]["notes"]
    for fringe in ("Wakad", "Hinjewadi", "Pirangut/Bhugaon", "Moshi/Charholi"):
        assert fringe in notes_text

    loc_df = load_locality_features_safe()
    assert set(mapping.keys()) == set(loc_df["locality_name"].astype(str))


def test_macro_correlation_matrices_psd() -> None:
    yaml_path = Path("data/assumptions/stochastic_calibration.yaml")
    data = _load_yaml_text(yaml_path.read_text(encoding="utf-8"))
    corr_cfg = data["macro_factor_correlations"]["value"]
    assert "variables" in corr_cfg and len(corr_cfg["variables"]) == 5
    assert "uc_delay_independence_note" in corr_cfg
    matrices = corr_cfg["scenario_matrices"]
    assert set(matrices.keys()) == {"low_stress", "base_assumption", "tightening_stress"}

    for scen, rows in matrices.items():
        mat = np.asarray(rows, dtype=np.float64)
        assert mat.shape == (5, 5), f"{scen} wrong shape: {mat.shape}"
        assert np.allclose(mat, mat.T, atol=1e-12), f"{scen} not symmetric"
        assert np.allclose(np.diag(mat), 1.0, atol=1e-12), f"{scen} diagonal != 1"
        assert np.all((mat >= -1.0) & (mat <= 1.0)), f"{scen} entry outside [-1, 1]"
        min_eig = float(np.min(np.linalg.eigvalsh(mat)))
        assert min_eig >= -1e-10, f"{scen} not PSD: min_eig={min_eig}"


def test_yaml_integrity_against_final_datasets() -> None:
    yaml_path = Path("data/assumptions/stochastic_calibration.yaml")
    data = _load_yaml_text(yaml_path.read_text(encoding="utf-8"))

    # 1. Recompute UC delay Beta-Binomial & Gamma severity across 40 unique pincodes
    loc_df = load_locality_features_safe()
    pin_df = deduplicate_maharera_by_pincode(loc_df)
    assert len(pin_df) == 40
    n_tot = pd.to_numeric(pin_df["maharera_total_projects"], errors="coerce").to_numpy(dtype=np.float64)
    ext = pd.to_numeric(pin_df["maharera_extended_projects_count"], errors="coerce").to_numpy(dtype=np.float64)
    lap = pd.to_numeric(pin_df["maharera_lapsed_or_abeyance_projects"], errors="coerce").to_numpy(dtype=np.float64)
    k_del = ext + lap
    assert np.all(k_del <= n_tot)

    bb = _fit_beta_binomial_mle(k_del, n_tot)
    assert bb["converged"] is True
    uc_yaml = data["uc_delay_hurdle_proxy"]["value"]
    assert uc_yaml["bb_alpha"] == pytest.approx(bb["alpha_bb"], abs=2e-3)
    assert uc_yaml["bb_beta"] == pytest.approx(bb["beta_bb"], abs=5e-3)
    assert uc_yaml["bb_prior_mean"] == pytest.approx(bb["prior_mean"], abs=5e-4)
    assert uc_yaml["bb_prior_effective_n"] == pytest.approx(bb["prior_effective_n"], abs=0.05)
    assert uc_yaml["pooled_raw_rate"] == pytest.approx(float(np.sum(k_del) / np.sum(n_tot)), abs=5e-4)

    d_pos = pd.to_numeric(pin_df["median_reported_delay_months_for_simulation"], errors="coerce").to_numpy(dtype=np.float64)
    d_pos = d_pos[np.isfinite(d_pos) & (d_pos > 0.0)]
    assert len(d_pos) == 39
    g_shape, g_scale, g_ok = _gamma_mle_zero_loc(d_pos)
    assert g_ok is True
    assert uc_yaml["severity_gamma_shape"] == pytest.approx(g_shape, abs=2e-3)
    assert uc_yaml["severity_gamma_scale"] == pytest.approx(g_scale, abs=2e-3)
    assert uc_yaml["severity_positive_median_months"] == pytest.approx(float(np.median(d_pos)), abs=0.02)

    # 2. Recompute macro volatility methods & verify YAML sync (no naive dlog_annualized_sd or se_ar1)
    macro_out, _ = compute_macro_volatility_methods()
    appr_yaml = data["appreciation_corridors"]["value"]
    for key in ("nhb_pune", "nhb_pcmc", "nhb_chakan", "rbi_pune"):
        y_cfg = appr_yaml[key]
        emp = macro_out[key]
        assert "dlog_annualized_sd_pct" not in y_cfg
        assert "se_ar1" not in y_cfg
        assert y_cfg["n_yoy"] == emp["n_yoy"]
        assert y_cfg["mu_yoy_pct"] == pytest.approx(emp["mu_yoy_pct"], abs=1e-3)
        assert y_cfg["sigma_yoy_pct"] == pytest.approx(emp["sigma_yoy_pct"], abs=1e-3)
        assert y_cfg["ar1_yoy"] == pytest.approx(emp["ar1_yoy"], abs=1e-3)
        assert y_cfg["n_eff_mean"] == pytest.approx(emp["n_eff_mean"], abs=2e-3)
        assert y_cfg["n_eff_var"] == pytest.approx(emp["n_eff_var"], abs=2e-3)
        assert y_cfg["se_rho"] == pytest.approx(emp["se_rho"], abs=1e-3)
        assert y_cfg["se_mean_ar_pct"] == pytest.approx(emp["se_mean_ar_pct"], abs=1e-3)
        assert y_cfg["sd_q_pct"] == pytest.approx(emp["sd_q_pct"], abs=1e-3)
        assert y_cfg["ar1_q"] == pytest.approx(emp["ar1_q"], abs=1e-3)
        assert y_cfg["ar1_4q_sum_sd_pct"] == pytest.approx(emp["ar1_4q_sum_sd_pct"], abs=1e-3)
        assert y_cfg["non_overlapping_offset_ns"] == emp["non_overlapping_offset_ns"]
        assert y_cfg["non_overlapping_yoy_sd_min_pct"] == pytest.approx(emp["non_overlapping_yoy_sd_min_pct"], abs=1e-3)
        assert y_cfg["non_overlapping_yoy_sd_max_pct"] == pytest.approx(emp["non_overlapping_yoy_sd_max_pct"], abs=1e-3)
        assert y_cfg["non_overlapping_stability_flag"] == emp["non_overlapping_stability_flag"]


def test_run_phase1_5_calibration_smoke(tmp_path: Path) -> None:
    payload = run_phase1_5_calibration(output_dir=tmp_path, seed=42)
    expected = [
        "01_eb_variance_decomposition.csv",
        "02_eb_log_yield.csv",
        "03_within_locality_dispersion.csv",
        "04_macro_volatility_methods.csv",
        "phase1_5_priors.json",
        "phase1_5_summary.md",
        "plots/fig1_eb_yield_shrinkage.png",
        "plots/fig2_within_locality_dispersion.png",
        "plots/fig3_dl_variance_decomposition.png",
    ]
    for rel in expected:
        p = tmp_path / rel
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty: {rel}"

    loaded = json.loads((tmp_path / "phase1_5_priors.json").read_text(encoding="utf-8"))
    assert loaded["metadata"]["cv_policy"] == CV_LEAKAGE_POLICY
    assert loaded["metadata"]["k_grid_policy"] == K_GRID_POLICY
    assert "dataset_fingerprints_sha256" in loaded["metadata"]
    assert loaded["metadata"]["packages"]["sklearn"] != "not_installed"
    assert loaded["metadata"]["packages"]["statsmodels"] != "not_installed"
    assert any(d["check"].startswith("optimizer-convergence-not-adequacy") for d in loaded["diagnostics"])
    assert "aundh_shops_sanity" in loaded["eb_log_yield"]
    assert all(r["student_t_df_capped"] <= 100.0 for r in loaded["hardened_phase1_distribution_audit"])

    # Phase 1.5.1 estimand & common-basis assertions
    assert loaded["eb_variance_decomposition"]["Flats_SALE_recent"]["estimand_label"] == "ASKING_PLUS_RECENT_REGISTERED_MIXTURE"
    assert loaded["eb_variance_decomposition"]["Flats_SALE_recent"]["n_verified_listing"] == 796
    assert loaded["eb_variance_decomposition"]["Flats_SALE_recent"]["n_registered_transaction"] == 132
    assert loaded["eb_variance_decomposition"]["Flats_RENT"]["n_verified_listing"] == 443
    assert loaded["eb_variance_decomposition"]["Flats_RENT"]["n_registered_transaction"] == 58
    assert loaded["eb_log_yield"]["houses"]["yield_basis_detail"] == "LOG_TOTAL_ANNUAL_RENT_TO_TOTAL_PRICE_COMMON_BASIS"
    assert loaded["eb_log_yield"]["houses"]["pooled_var_dl"]["estimator_role"] == "PRIMARY"
    assert loaded["eb_log_yield"]["houses"]["locality_var_dl"]["estimator_role"] == "SENSITIVITY"

    macro_df = pd.read_csv(tmp_path / "04_macro_volatility_methods.csv")
    assert "dlog_annualized_sd_pct" not in macro_df.columns
    assert "se_ar" not in macro_df.columns
    assert {"se_rho", "se_mean_ar_pct", "ar1_4q_sum_sd_pct", "non_overlapping_stability_flag"}.issubset(macro_df.columns)
    assert macro_df.loc[macro_df["corridor"] == "rbi_pune", "non_overlapping_stability_flag"].iloc[0] == "UNSTABLE_TINY_OFFSET_N"

    disp_df = pd.read_csv(tmp_path / "03_within_locality_dispersion.csv")
    assert {"Houses_SALE_total", "Houses_SALE_builtup_ppsf", "Houses_SALE_plot_ppsf"}.issubset(set(disp_df["segment"]))

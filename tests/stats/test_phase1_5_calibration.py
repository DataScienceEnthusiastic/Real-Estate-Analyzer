from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.assumptions.defaults import _load_yaml_text
from src.stats.phase1_5_calibration_priors import (
    CV_LEAKAGE_POLICY,
    K_GRID_POLICY,
    STUDENT_T_DF_CAP,
    _dersimonian_laird_fit,
    _fit_bounded_student_t,
    compute_ar1_neff,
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
    res = compute_ar1_neff(n=27, rho=0.80)
    assert res["n_eff_mean"] == pytest.approx(27.0 * (0.20 / 1.80))
    assert res["n_eff_var"] == pytest.approx(27.0 * (1.0 - 0.64) / (1.0 + 0.64))
    assert res["se_ar"] == pytest.approx(math.sqrt((1.0 - 0.64) / 27.0))

    zero_rho = compute_ar1_neff(n=20, rho=0.0)
    assert zero_rho["n_eff_mean"] == pytest.approx(20.0)
    assert zero_rho["n_eff_var"] == pytest.approx(20.0)
    assert zero_rho["se_ar"] == pytest.approx(math.sqrt(1.0 / 20.0))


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


def test_run_phase1_5_calibration_smoke(tmp_path: Path) -> None:
    payload = run_phase1_5_calibration(output_dir=tmp_path, seed=42)
    expected = [
        "01_eb_variance_decomposition.csv",
        "02_eb_log_yield.csv",
        "03_within_locality_dispersion.csv",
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
    assert any(d["check"].startswith("optimizer-convergence-not-adequacy") for d in loaded["diagnostics"])
    assert "aundh_shops_sanity" in loaded["eb_log_yield"]
    assert all(r["student_t_df_capped"] <= 100.0 for r in loaded["hardened_phase1_distribution_audit"])

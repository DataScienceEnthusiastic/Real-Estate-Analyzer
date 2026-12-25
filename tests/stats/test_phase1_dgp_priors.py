from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.stats.data_loader_v2 import (
    classify_deed_recency,
    deduplicate_maharera_by_pincode,
    load_asset_model_ready,
)
from src.stats.phase1_dgp_priors import (
    audit_macro_cycles_and_rates,
    audit_price_rent_distributions,
    compute_locality_paired_ratio,
    compute_yield_shrinkage_sensitivity,
    fit_maharera_bayesian_priors,
    run_phase1_dgp_audit,
)


def _synthetic_maharera_df() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "pincode": "411001",
            "locality_name": "Camp",
            "pune_zone": "Central",
            "maharera_total_projects": 100,
            "maharera_completed_projects": 40,
            "maharera_ongoing_projects": 40,
            "maharera_lapsed_or_abeyance_projects": 20,
            "maharera_extended_projects_count": 10,
            "median_reported_delay_months": 12.0,
            "median_reported_delay_months_for_simulation": 12.0,
        },
        {
            "pincode": "411001",
            "locality_name": "Koregaon Park",
            "pune_zone": "East",
            "maharera_total_projects": 100,
            "maharera_completed_projects": 40,
            "maharera_ongoing_projects": 40,
            "maharera_lapsed_or_abeyance_projects": 20,
            "maharera_extended_projects_count": 10,
            "median_reported_delay_months": 12.0,
            "median_reported_delay_months_for_simulation": 12.0,
        },
        {
            "pincode": "411099",
            "locality_name": "Small Area",
            "pune_zone": "North",
            "maharera_total_projects": 5,
            "maharera_completed_projects": 1,
            "maharera_ongoing_projects": 1,
            "maharera_lapsed_or_abeyance_projects": 3,
            "maharera_extended_projects_count": 0,
            "median_reported_delay_months": np.nan,
            "median_reported_delay_months_for_simulation": 0.0,
        },
        {
            "pincode": "411088",
            "locality_name": "Large Area",
            "pune_zone": "West",
            "maharera_total_projects": 500,
            "maharera_completed_projects": 300,
            "maharera_ongoing_projects": 150,
            "maharera_lapsed_or_abeyance_projects": 50,
            "maharera_extended_projects_count": 40,
            "median_reported_delay_months": 18.0,
            "median_reported_delay_months_for_simulation": 18.0,
        },
        {
            "pincode": "411077",
            "locality_name": "Mid Area",
            "pune_zone": "South",
            "maharera_total_projects": 80,
            "maharera_completed_projects": 30,
            "maharera_ongoing_projects": 30,
            "maharera_lapsed_or_abeyance_projects": 20,
            "maharera_extended_projects_count": 8,
            "median_reported_delay_months": 8.0,
            "median_reported_delay_months_for_simulation": 8.0,
        },
    ])


def test_deduplicate_maharera_succeeds_when_consistent_and_raises_on_conflict() -> None:
    consistent = _synthetic_maharera_df()
    dedup = deduplicate_maharera_by_pincode(consistent)
    assert len(dedup) == 4
    assert dedup["pincode"].nunique() == 4

    conflicting = consistent.copy()
    conflicting.loc[1, "maharera_total_projects"] = 115
    with pytest.raises(ValueError, match="411001"):
        deduplicate_maharera_by_pincode(conflicting)


def test_classify_deed_recency_and_active_listing_preservation() -> None:
    sample = pd.DataFrame([
        {"observation_type": "REGISTERED_TRANSACTION", "transaction_year": 2022.0, "is_stale_deed": True},
        {"observation_type": "REGISTERED_TRANSACTION", "transaction_year": 2025.0, "is_stale_deed": False},
        {"observation_type": "REGISTERED_TRANSACTION", "transaction_year": np.nan, "is_stale_deed": False},
        {"observation_type": "VERIFIED_LISTING", "transaction_year": np.nan, "is_stale_deed": False},
    ])
    classified = classify_deed_recency(sample).tolist()
    assert classified == [
        "STALE_DEED",
        "VERIFIED_RECENT_DEED",
        "UNDATED_REGISTERED_DEED",
        "ACTIVE_LISTING",
    ]

    strict_flats = load_asset_model_ready("flats", side="SALE", exclude_stale_deeds=True, exclude_undated_registered=True)
    sens_flats = load_asset_model_ready("flats", side="SALE", exclude_stale_deeds=True, exclude_undated_registered=False)
    assert "STALE_DEED" not in set(strict_flats["deed_recency_status"])
    assert "UNDATED_REGISTERED_DEED" not in set(strict_flats["deed_recency_status"])
    assert (strict_flats["deed_recency_status"] == "ACTIVE_LISTING").sum() == (
        sens_flats["deed_recency_status"] == "ACTIVE_LISTING"
    ).sum()


def test_distribution_fitting_known_lognormal_and_student_t_flag_and_reproducibility() -> None:
    rng = np.random.default_rng(123)
    logn_vals = rng.lognormal(mean=9.5, sigma=0.3, size=1000)
    norm_vals = rng.normal(loc=10000.0, scale=800.0, size=1000)

    df_a = audit_price_rent_distributions(
        segments={"syn_logn": (logn_vals, 0), "syn_norm": (norm_vals, 0)},
        seed=42,
        n_boot_gof=60,
    )
    df_b = audit_price_rent_distributions(
        segments={"syn_logn": (logn_vals, 0), "syn_norm": (norm_vals, 0)},
        seed=42,
        n_boot_gof=60,
    )
    pd.testing.assert_frame_equal(df_a, df_b)

    row_logn = df_a.loc[df_a["segment"] == "syn_logn"].iloc[0]
    assert row_logn["aic_lognormal"] < row_logn["aic_normal"]
    assert 0.0 <= row_logn["normal_prob_nonpositive"] <= 1.0
    assert row_logn["gof_inference_scope"] == "DESCRIPTIVE_POOLED_IID_APPROX_CLUSTERED_DATA"

    # Student-t near-Normal flag triggers on Normal log-data (large df)
    exp_norm = np.exp(rng.normal(loc=9.0, scale=0.2, size=800))
    df_t = audit_price_rent_distributions(segments={"exp_norm": (exp_norm, 0)}, seed=7, n_boot_gof=10)
    assert bool(df_t.iloc[0]["student_t_near_normal_flag"]) is bool(df_t.iloc[0]["student_t_df"] > 100.0)


def test_maharera_shrinkage_invariants_and_delay_scope() -> None:
    priors, post_df = fit_maharera_bayesian_priors(_synthetic_maharera_df())
    prior_mean = priors["beta_binomial_lapsed"]["prior_mean"]
    assert priors["pincode_delay_distribution"]["delay_observation_unit"] == "PINCODE"
    assert priors["pincode_delay_distribution"]["delay_model_scope"] == "PINCODE_LEVEL_PRIOR_NOT_PROJECT_HAZARD"

    # Posterior mean lies between raw share and prior mean
    for r in post_df.itertuples():
        lo = min(r.raw_lapsed_share, prior_mean) - 1e-9
        hi = max(r.raw_lapsed_share, prior_mean) + 1e-9
        assert lo <= r.posterior_lapsed_mean <= hi

    # Small-n group shrinks strictly more toward prior than large-n group
    small_w = float(post_df.loc[post_df["locality_name"] == "Small Area", "shrinkage_weight_n_over_n_plus_prior"].iloc[0])
    large_w = float(post_df.loc[post_df["locality_name"] == "Large Area", "shrinkage_weight_n_over_n_plus_prior"].iloc[0])
    assert small_w < large_w

    # Dirichlet shares sum strictly to 1.0
    dm_sum = (
        post_df["dirichlet_post_completed_share"]
        + post_df["dirichlet_post_ongoing_share"]
        + post_df["dirichlet_post_lapsed_share"]
    )
    assert np.allclose(dm_sum, 1.0, atol=1e-9)


def test_locality_paired_ratio_recovery_and_yield_shrinkage_bounds() -> None:
    rows = []
    rng = np.random.default_rng(77)
    for idx in range(12):
        ask_ppsf = 10000.0 + idx * 500.0
        reg_ppsf = ask_ppsf * 0.80 * float(np.exp(rng.normal(0.0, 0.02)))
        for _ in range(4):
            rows.append({"pincode": f"4110{idx:02d}", "locality_name": f"Loc{idx}", "observation_type": "VERIFIED_LISTING", "target_price_per_sqft": ask_ppsf})
            rows.append({"pincode": f"4110{idx:02d}", "locality_name": f"Loc{idx}", "observation_type": "REGISTERED_TRANSACTION", "target_price_per_sqft": reg_ppsf})
    paired_summary, _ = compute_locality_paired_ratio(pd.DataFrame(rows), seed=42, n_boot_ci=500)
    assert paired_summary["reliability_status"] == "WARN"  # n_pairs = 12 < 25
    assert paired_summary["comparison_unit"] == "LOCALITY_MEDIANS_NOT_PROPERTY_PAIRED"
    assert paired_summary["exp_mean_ci_low_95"] <= 0.80 <= paired_summary["exp_mean_ci_high_95"]

    ms = pd.DataFrame([
        {"locality_name": "A", "pincode": "411001", "pune_zone": "East", "flats_sale_n": 10, "flats_rent_n": 5, "flats_implied_gross_yield_pct": 2.0},
        {"locality_name": "B", "pincode": "411002", "pune_zone": "East", "flats_sale_n": 20, "flats_rent_n": 20, "flats_implied_gross_yield_pct": 4.0},
        {"locality_name": "C", "pincode": "411003", "pune_zone": "East", "flats_sale_n": 15, "flats_rent_n": 8, "flats_implied_gross_yield_pct": 6.0},
    ])
    ydf = compute_yield_shrinkage_sensitivity(ms, k_grid=(5, 10, 15, 20))
    for r in ydf.itertuples():
        lo = min(r.local_yield_pct, r.zone_median_yield_pct) - 1e-9
        hi = max(r.local_yield_pct, r.zone_median_yield_pct) + 1e-9
        assert lo <= r.shrunk_yield_pct <= hi


def test_macro_regression_known_truth_and_gap_quarter_safety() -> None:
    rng = np.random.default_rng(99)
    quarters = []
    # Intentional gap at 2020-Q2 to confirm calendar-lag safety
    for yr in range(2019, 2025):
        for q in range(1, 5):
            if yr == 2020 and q == 2:
                continue
            quarters.append((f"{yr}-Q{q}", f"{yr}-{(q - 1) * 3 + 1:02d}-01"))

    n = len(quarters)
    repo = np.linspace(4.0, 6.5, n) + rng.normal(0.0, 0.25, n)
    sbi = 3.0 + 0.75 * repo + rng.normal(0.0, 0.05, n)
    macro_df = pd.DataFrame({
        "year_quarter": [q[0] for q in quarters],
        "quarter_start_date": [q[1] for q in quarters],
        "nhb_segment_id": [1] + [2] * (n - 1),
        "nhb_pune_hpi_assessment_yoy_pct": [np.nan] * 4 + list(rng.normal(5.0, 2.0, n - 4)),
        "nhb_pcmc_hpi_assessment_yoy_pct": [np.nan] * 4 + list(rng.normal(4.5, 2.5, n - 4)),
        "nhb_chakan_hpi_assessment_yoy_pct": [np.nan] * 4 + list(rng.normal(3.0, 3.0, n - 4)),
        "rbi_pune_hpi_yoy_pct": list(rng.normal(6.0, 2.0, n)),
        "rbi_repo_rate_pct": repo,
        "sbi_base_home_loan_rate_pct": sbi,
    })

    summary, _ = audit_macro_cycles_and_rates(macro_df)
    assert "2020-Q2" in summary["missing_calendar_quarters"]
    assert summary["covid_regime_confounded"] is True
    assert summary["do_not_use_raw_rate_hpi_corr_as_causal"] is True
    lvl0 = summary["repo_to_sbi_passthrough"]["levels_lag0"]
    assert lvl0["coefficients"]["intercept"]["coef"] == pytest.approx(3.0, abs=0.25)
    assert lvl0["coefficients"]["repo_lag0"]["coef"] == pytest.approx(0.75, abs=0.05)
    assert np.isfinite(summary["repo_to_sbi_passthrough"]["first_diff_lag0_lag1"]["r2"])


def test_run_phase1_dgp_audit_end_to_end_smoke(tmp_path: Path) -> None:
    payload = run_phase1_dgp_audit(
        output_dir=tmp_path,
        seed=42,
        n_boot_gof=50,
        n_boot_ci=200,
    )
    expected_files = [
        "01_distribution_gof_audit.csv",
        "02_maharera_bayesian_posteriors.csv",
        "03_flats_ask_to_close_paired.csv",
        "04_yield_shrinkage_sensitivity.csv",
        "05_macro_corridor_calibration.csv",
        "phase1_priors.json",
        "phase1_summary.md",
        "plots/fig1_log_price_qq_grid.png",
        "plots/fig2_maharera_shrinkage_caterpillar.png",
        "plots/fig3_macro_corridors_and_passthrough.png",
    ]
    for rel in expected_files:
        fpath = tmp_path / rel
        assert fpath.exists() and fpath.stat().st_size > 0, f"Missing or empty: {rel}"

    loaded = json.loads((tmp_path / "phase1_priors.json").read_text(encoding="utf-8"))
    assert "dataset_fingerprints_sha256" in loaded["metadata"]
    assert "packages" in loaded["metadata"]
    assert loaded["priors"]["maharera"]["pincode_delay_distribution"]["delay_observation_unit"] == "PINCODE"
    assert loaded["priors"]["macro"]["covid_regime_confounded"] is True
    assert len(loaded["diagnostics"]) > 0

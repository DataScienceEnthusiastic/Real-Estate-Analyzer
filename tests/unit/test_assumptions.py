from __future__ import annotations

import pytest

from src.assumptions import (
    AssumptionRegistry,
    MissingAssumptionError,
    load_assumptions_from_yaml,
    load_default_assumption_registry,
    load_scenario_set,
    load_underwriting_profile,
)


def test_load_default_assumption_registry_loads_all_domains() -> None:
    registry = load_default_assumption_registry()
    assert isinstance(registry, AssumptionRegistry)
    assert registry.get_value("stamp_duty_urban_male_pct") == pytest.approx(0.07)
    assert registry.get_value("ltcg_tax_rate_post_july2024_pct") == pytest.approx(0.125)
    assert registry.get_value("liquid_benchmark_fd_rate_pct") == pytest.approx(0.0605)
    assert len(registry.low_confidence_items()) > 0


def test_missing_assumption_raises_explicit_error() -> None:
    registry = load_default_assumption_registry()
    with pytest.raises(MissingAssumptionError, match="Do not hardcode a fallback"):
        registry.get("nonexistent_regulatory_key")


def test_invalid_yaml_fails_loudly(tmp_path) -> None:
    bad_file = tmp_path / "bad_assumptions.yaml"
    bad_file.write_text(
        "sample_key:\n  key: sample_key\n  value: 0.10\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing required fields"):
        load_assumptions_from_yaml(bad_file)


def test_invalid_confidence_fails_loudly(tmp_path) -> None:
    bad_file = tmp_path / "bad_conf.yaml"
    bad_file.write_text(
        "sample_key:\n"
        "  key: sample_key\n"
        "  value: 0.10\n"
        "  unit: fraction\n"
        "  category: tax\n"
        "  source_name: test\n"
        "  confidence: super_high\n"
        "  override_allowed: false\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid confidence"):
        load_assumptions_from_yaml(bad_file)


def test_default_construction_disbursement_schedule_sums_to_one() -> None:
    registry = load_default_assumption_registry()
    schedule = registry.get_value("default_construction_disbursement_schedule")
    assert isinstance(schedule, list)
    assert len(schedule) >= 4
    total_pct = sum(float(tranche["percentage"]) for tranche in schedule)
    assert total_pct == pytest.approx(1.0)


def test_scenario_set_and_underwriting_profile_load() -> None:
    scenarios = load_scenario_set("pune_default_scenario_set")
    assert {"base", "upside", "downside"}.issubset(scenarios.keys())

    moderate = load_underwriting_profile("moderate")
    assert moderate["max_foir_pass"] == pytest.approx(0.40)
    assert moderate["gate4_risk_premium_pct"] == pytest.approx(4.0)

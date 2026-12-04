from __future__ import annotations

from datetime import date, datetime
from functools import lru_cache
import os
from pathlib import Path
from typing import Any, Optional
import yaml

from src.assumptions.models import Assumption
from src.assumptions.registry import AssumptionRegistry

DEFAULT_ASSUMPTIONS_DIR = Path(__file__).resolve().parents[2] / "data" / "assumptions"

_REQUIRED_FIELDS = {
    "key",
    "value",
    "unit",
    "category",
    "source_name",
    "confidence",
    "override_allowed",
}
_VALID_CONFIDENCE = {"high", "medium", "low"}


def _parse_optional_date(raw: Any, field_name: str, key: str) -> Optional[date]:
    if raw is None or raw == "":
        return None
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    if isinstance(raw, str):
        return date.fromisoformat(raw.strip())
    raise ValueError(f"Invalid date for {key}.{field_name}: {raw!r}")


def _parse_optional_datetime(raw: Any, field_name: str, key: str) -> Optional[datetime]:
    if raw is None or raw == "":
        return None
    if isinstance(raw, datetime):
        return raw
    if isinstance(raw, date):
        return datetime(raw.year, raw.month, raw.day)
    if isinstance(raw, str):
        return datetime.fromisoformat(raw.strip())
    raise ValueError(f"Invalid datetime for {key}.{field_name}: {raw!r}")


def _parse_assumption_record(top_key: str, item: dict[str, Any], path: Path) -> Assumption:
    if not isinstance(item, dict):
        raise ValueError(f"Expected mapping for assumption '{top_key}' in {path}")
    missing = _REQUIRED_FIELDS - set(item.keys())
    if missing:
        raise ValueError(f"Assumption '{top_key}' in {path} missing required fields: {sorted(missing)}")

    key = str(item["key"]).strip()
    if key != top_key:
        raise ValueError(f"Assumption key mismatch in {path}: block '{top_key}' vs key '{key}'")

    confidence = str(item["confidence"]).strip().lower()
    if confidence not in _VALID_CONFIDENCE:
        raise ValueError(f"Assumption '{key}' in {path} has invalid confidence '{confidence}'")

    return Assumption(
        key=key,
        value=item["value"],
        unit=str(item["unit"]).strip(),
        category=str(item["category"]).strip(),
        geography=str(item["geography"]).strip() if item.get("geography") is not None else None,
        valid_from=_parse_optional_date(item.get("valid_from"), "valid_from", key),
        valid_to=_parse_optional_date(item.get("valid_to"), "valid_to", key),
        source_name=str(item["source_name"]).strip(),
        source_url=str(item["source_url"]).strip() if item.get("source_url") else None,
        confidence=confidence,  # type: ignore[arg-type]
        last_updated=_parse_optional_datetime(item.get("last_updated"), "last_updated", key),
        override_allowed=bool(item["override_allowed"]),
        notes=str(item.get("notes") or "").strip(),
    )


def load_assumptions_from_yaml(path: str | Path) -> AssumptionRegistry:
    """Loads and strictly validates an AssumptionRegistry from a YAML file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Assumptions YAML not found at: {file_path}")

    with file_path.open("r", encoding="utf-8") as fh:
        raw_data = yaml.safe_load(fh)

    if not isinstance(raw_data, dict):
        raise ValueError(f"Expected YAML mapping in {file_path}")

    records: dict[str, Assumption] = {}
    for top_key, item in raw_data.items():
        records[str(top_key)] = _parse_assumption_record(str(top_key), item, file_path)
    return AssumptionRegistry(assumptions=records)


@lru_cache(maxsize=4)
def load_default_assumption_registry(assumptions_dir: Optional[str] = None) -> AssumptionRegistry:
    """Loads statutory, tax, and Pune market default assumptions into one registry."""
    base_dir = Path(assumptions_dir) if assumptions_dir else DEFAULT_ASSUMPTIONS_DIR
    yaml_files = [
        "statutory_maharashtra_property.yaml",
        "tax_india_property.yaml",
        "market_pune_defaults.yaml",
    ]
    combined: dict[str, Assumption] = {}
    for fname in yaml_files:
        reg = load_assumptions_from_yaml(base_dir / fname)
        combined.update(reg.assumptions)
    return AssumptionRegistry(assumptions=combined)


def load_scenario_set(
    set_name: str = "pune_default_scenario_set",
    path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Loads configured scenario shock definitions from scenario_sets.yaml."""
    file_path = Path(path) if path else DEFAULT_ASSUMPTIONS_DIR / "scenario_sets.yaml"
    if not file_path.exists():
        raise FileNotFoundError(f"Scenario sets YAML not found at: {file_path}")
    with file_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict) or set_name not in data:
        raise KeyError(f"Scenario set '{set_name}' not found in {file_path}")
    return data[set_name]


def load_underwriting_profile(
    profile_name: str = "moderate",
    path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Loads decision-gate underwriting threshold profile from underwriting_profiles.yaml."""
    file_path = Path(path) if path else DEFAULT_ASSUMPTIONS_DIR / "underwriting_profiles.yaml"
    if not file_path.exists():
        raise FileNotFoundError(f"Underwriting profiles YAML not found at: {file_path}")
    with file_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict) or profile_name not in data:
        raise KeyError(f"Underwriting profile '{profile_name}' not found in {file_path}")
    return data[profile_name]

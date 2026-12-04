from __future__ import annotations

from datetime import date, datetime
from functools import lru_cache
import os
from pathlib import Path
from typing import Any, Optional

try:
    import yaml  # type: ignore[import-untyped]
except ModuleNotFoundError:  # pragma: no cover - fallback for hot-reloaded envs before PyYAML install
    yaml = None

from src.assumptions.models import Assumption
from src.assumptions.registry import AssumptionRegistry

DEFAULT_ASSUMPTIONS_DIR = Path(__file__).resolve().parents[2] / "data" / "assumptions"


def _parse_yaml_scalar(raw: str) -> Any:
    val = raw.strip()
    if not val or val in {"null", "Null", "NULL", "~"}:
        return None
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    lower = val.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    try:
        if "." in val or "e" in lower:
            return float(val)
        return int(val)
    except ValueError:
        return val


def _strip_yaml_comment(line: str) -> str:
    in_quote: Optional[str] = None
    for idx, ch in enumerate(line):
        if ch in {"'", '"'}:
            if in_quote == ch:
                in_quote = None
            elif in_quote is None:
                in_quote = ch
        elif ch == "#" and in_quote is None and (idx == 0 or line[idx - 1].isspace()):
            return line[:idx]
    return line


def _fallback_safe_load_yaml(text: str) -> Any:
    """Zero-dependency subset parser supporting mappings and lists of mappings when PyYAML is unavailable."""
    tokens: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        cleaned = _strip_yaml_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        tokens.append((indent, cleaned.lstrip(" ")))

    if not tokens:
        return None

    def parse_block(idx: int, min_indent: int) -> tuple[Any, int]:
        if tokens[idx][1].startswith("- "):
            items: list[Any] = []
            list_indent = tokens[idx][0]
            while idx < len(tokens) and tokens[idx][0] == list_indent and tokens[idx][1].startswith("- "):
                item_text = tokens[idx][1][2:].strip()
                if ":" in item_text and (item_text.endswith(":") or ": " in item_text):
                    k, _, v = item_text.partition(":")
                    item_dict: dict[str, Any] = {}
                    k = k.strip()
                    v = v.strip()
                    idx += 1
                    if v:
                        item_dict[k] = _parse_yaml_scalar(v)
                    elif idx < len(tokens) and tokens[idx][0] > list_indent:
                        item_dict[k], idx = parse_block(idx, list_indent + 1)
                    else:
                        item_dict[k] = None
                    if idx < len(tokens) and tokens[idx][0] > list_indent and not tokens[idx][1].startswith("- "):
                        nested, idx = parse_block(idx, tokens[idx][0])
                        if isinstance(nested, dict):
                            item_dict.update(nested)
                    items.append(item_dict)
                else:
                    items.append(_parse_yaml_scalar(item_text))
                    idx += 1
            return items, idx

        mapping: dict[str, Any] = {}
        map_indent = tokens[idx][0]
        while idx < len(tokens) and tokens[idx][0] == map_indent and not tokens[idx][1].startswith("- "):
            line_text = tokens[idx][1]
            if line_text.endswith(":"):
                k = line_text[:-1].strip()
                idx += 1
                if idx < len(tokens) and tokens[idx][0] > map_indent:
                    mapping[k], idx = parse_block(idx, map_indent + 1)
                else:
                    mapping[k] = None
            elif ": " in line_text:
                k, _, v = line_text.partition(": ")
                mapping[k.strip()] = _parse_yaml_scalar(v)
                idx += 1
            else:
                raise ValueError(f"Unsupported YAML line in fallback parser: {line_text!r}")
        return mapping, idx

    parsed, _ = parse_block(0, 0)
    return parsed


def _load_yaml_text(text: str) -> Any:
    if yaml is not None:
        return yaml.safe_load(text)
    return _fallback_safe_load_yaml(text)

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

    raw_data = _load_yaml_text(file_path.read_text(encoding="utf-8"))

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
    data = _load_yaml_text(file_path.read_text(encoding="utf-8"))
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
    data = _load_yaml_text(file_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or profile_name not in data:
        raise KeyError(f"Underwriting profile '{profile_name}' not found in {file_path}")
    return data[profile_name]

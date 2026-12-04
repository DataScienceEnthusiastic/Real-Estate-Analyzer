from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from src.version import ENGINE_VERSION


@dataclass(frozen=True)
class RunMetadata:
    """Reproducibility and rule-version metadata for a single underwriting run."""

    run_id: str
    created_at: datetime
    engine_version: str
    assumption_set_name: str
    tax_rule_set_name: str
    market_data_snapshot_name: str


def build_run_metadata(
    assumption_set_name: str = "pune_default_assumptions",
    tax_rule_set_name: str = "India Income-tax Act Post-July-2024 Baseline",
    market_data_snapshot_name: str = "pune_locality_master_v3 + pune_unit_market_data_v3",
    created_at: Optional[datetime] = None,
) -> RunMetadata:
    """Generates a deterministic REA-YYYYMMDD-HHMMSS RunMetadata object."""
    ts = created_at or datetime.now(timezone.utc)
    run_id = f"REA-{ts.strftime('%Y%m%d-%H%M%S')}"
    return RunMetadata(
        run_id=run_id,
        created_at=ts,
        engine_version=ENGINE_VERSION,
        assumption_set_name=assumption_set_name,
        tax_rule_set_name=tax_rule_set_name,
        market_data_snapshot_name=market_data_snapshot_name,
    )

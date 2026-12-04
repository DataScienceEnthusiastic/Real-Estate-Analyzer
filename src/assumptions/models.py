from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Literal, Optional, Union

AssumptionValue = Union[int, float, str, bool, list[Any], dict[str, Any]]


@dataclass(frozen=True)
class Assumption:
    """Single source-attributed model or statutory assumption."""

    key: str
    value: AssumptionValue
    unit: str
    category: str
    geography: Optional[str]
    valid_from: Optional[date]
    valid_to: Optional[date]
    source_name: str
    source_url: Optional[str]
    confidence: Literal["high", "medium", "low"]
    last_updated: Optional[datetime]
    override_allowed: bool
    notes: str = ""

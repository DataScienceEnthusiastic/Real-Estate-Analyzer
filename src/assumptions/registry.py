from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.assumptions.models import Assumption


class MissingAssumptionError(KeyError):
    """Raised when a required assumption key is absent from the registry."""


@dataclass
class AssumptionRegistry:
    """Strict key-value registry rejecting silent fallbacks."""

    assumptions: dict[str, Assumption]

    def get(self, key: str) -> Assumption:
        if key not in self.assumptions:
            raise MissingAssumptionError(
                f"Missing assumption: {key}. Do not hardcode a fallback. "
                "Add this assumption to data/assumptions with source metadata."
            )
        return self.assumptions[key]

    def get_value(self, key: str) -> Any:
        return self.get(key).value

    def list_used(self, keys: list[str]) -> list[Assumption]:
        return [self.get(k) for k in keys]

    def low_confidence_items(self) -> list[Assumption]:
        return [a for a in self.assumptions.values() if a.confidence == "low"]

    def merge(self, other: AssumptionRegistry) -> AssumptionRegistry:
        merged = dict(self.assumptions)
        merged.update(other.assumptions)
        return AssumptionRegistry(assumptions=merged)

"""Structured, source-aware assumption registry for financial calculations."""

from src.assumptions.defaults import (
    DEFAULT_ASSUMPTIONS_DIR,
    load_assumptions_from_yaml,
    load_default_assumption_registry,
    load_scenario_set,
    load_underwriting_profile,
)
from src.assumptions.models import Assumption, AssumptionValue
from src.assumptions.registry import AssumptionRegistry, MissingAssumptionError

__all__ = [
    "Assumption",
    "AssumptionRegistry",
    "AssumptionValue",
    "DEFAULT_ASSUMPTIONS_DIR",
    "MissingAssumptionError",
    "load_assumptions_from_yaml",
    "load_default_assumption_registry",
    "load_scenario_set",
    "load_underwriting_profile",
]

from __future__ import annotations

from typing import Optional

from src.assumptions import AssumptionRegistry, load_default_assumption_registry


def get_registry(assumptions: Optional[AssumptionRegistry]) -> AssumptionRegistry:
    """Returns provided AssumptionRegistry or loads the validated default registry."""
    return assumptions if assumptions is not None else load_default_assumption_registry()

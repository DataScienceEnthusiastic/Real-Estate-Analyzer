from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CalculationTrace:
    """Audit record explaining how a single output value was derived."""

    output_name: str
    formula: str
    inputs: dict[str, Any]
    result: Any
    assumptions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class TraceCollector:
    """Mutable collector accumulating calculation trace entries during an engine run."""

    traces: list[CalculationTrace] = field(default_factory=list)

    def add(
        self,
        output_name: str,
        formula: str,
        inputs: dict[str, Any],
        result: Any,
        assumptions: list[str] | None = None,
        warnings: list[str] | None = None,
    ) -> None:
        self.traces.append(
            CalculationTrace(
                output_name=output_name,
                formula=formula,
                inputs=inputs,
                result=result,
                assumptions=assumptions or [],
                warnings=warnings or [],
            )
        )

    def by_output(self, output_name: str) -> list[CalculationTrace]:
        return [t for t in self.traces if t.output_name == output_name]

    def extend(self, other: TraceCollector) -> None:
        self.traces.extend(other.traces)

    def to_records(self) -> list[dict[str, Any]]:
        return [
            {
                "Output": t.output_name,
                "Formula": t.formula,
                "Inputs": ", ".join(f"{k}={v}" for k, v in t.inputs.items()),
                "Assumptions": ", ".join(t.assumptions),
                "Result": t.result,
                "Warnings": "; ".join(t.warnings),
            }
            for t in self.traces
        ]

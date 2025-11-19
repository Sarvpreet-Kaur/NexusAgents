from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Protocol, runtime_checkable


@dataclass
class ToolContext:
    trace_id: str | None = None
    deadline_ms: int | None = None
    extras: Dict[str, Any] | None = None


@runtime_checkable
class Tool(Protocol):
    name: str

    def validate(self, data: Dict[str, Any]) -> Dict[str, Any]:
        ...

    def execute(self, input_data: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
        ...


def assert_required(data: Dict[str, Any], required: list[str]) -> None:
    for key in required:
        if key not in data:
            raise ValueError(f"Missing required field: {key}")



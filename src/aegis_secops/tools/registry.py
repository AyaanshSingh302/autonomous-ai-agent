"""Tool registry and execution dispatcher."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from aegis_secops.engine.policy import HumanApprovalRequired
from aegis_secops.llm.base import ToolSchema
from aegis_secops.models import ToolCall, ToolResult

ToolHandler = Callable[[dict[str, Any]], str]


@dataclass(frozen=True)
class ToolDefinition:
    schema: ToolSchema
    handler: ToolHandler


class ToolRegistry:
    """Manages tool schemas and safely executes tool calls."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, definition: ToolDefinition) -> None:
        self._tools[definition.schema.name] = definition

    def schemas(self) -> list[ToolSchema]:
        return [defn.schema for defn in self._tools.values()]

    def subset(self, names: list[str]) -> list[ToolSchema]:
        return [self._tools[n].schema for n in names if n in self._tools]

    def execute(self, call: ToolCall) -> ToolResult:
        defn = self._tools.get(call.name)
        if defn is None:
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                success=False,
                output="",
                error=f"Unknown tool '{call.name}'.",
            )
        try:
            output = defn.handler(call.arguments or {})
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                success=True,
                output=output,
            )
        except HumanApprovalRequired as exc:
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                success=False,
                output="",
                error=f"HUMAN_APPROVAL_REQUIRED ({exc.action_type}): {exc.description}",
                requires_approval=True,
            )
        except Exception as exc:
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                success=False,
                output="",
                error=f"{type(exc).__name__}: {exc}",
            )

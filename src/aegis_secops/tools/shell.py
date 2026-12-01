"""Sandboxed shell execution tool."""

from __future__ import annotations

import subprocess
from typing import Any

from aegis_secops.engine.policy import AutonomyPolicy
from aegis_secops.llm.base import ToolSchema
from aegis_secops.tools.registry import ToolDefinition, ToolRegistry

MAX_OUTPUT_CHARS = 12_000


def register_shell_tool(
    registry: ToolRegistry,
    policy: AutonomyPolicy,
    timeout_s: int = 45,
) -> None:
    def run_command(args: dict[str, Any]) -> str:
        command = str(args.get("command", ""))
        policy.check_command(command)
        cwd = policy.resolve_workspace_path(str(args.get("working_dir", ".")))
        if not cwd.is_dir():
            raise NotADirectoryError(f"Invalid working_dir: {args.get('working_dir')}")

        proc = subprocess.run(
            command,
            shell=True,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        parts = [f"Exit code: {proc.returncode}"]
        if proc.stdout.strip():
            parts.append(f"STDOUT:\n{proc.stdout.strip()[:MAX_OUTPUT_CHARS]}")
        if proc.stderr.strip():
            parts.append(f"STDERR:\n{proc.stderr.strip()[:MAX_OUTPUT_CHARS]}")
        return "\n\n".join(parts)

    registry.register(
        ToolDefinition(
            schema=ToolSchema(
                name="run_command",
                description="Run a workspace-scoped shell command to analyze logs, run tests, or verify changes.",
                parameters={
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "working_dir": {"type": "string"},
                    },
                    "required": ["command"],
                },
            ),
            handler=run_command,
        )
    )

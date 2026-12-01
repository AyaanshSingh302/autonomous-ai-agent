"""Safety guardrails, workspace path confinement, HITL policy, and loop detection."""

from __future__ import annotations

import json
import re
from collections import deque
from pathlib import Path
from typing import Callable

ApprovalCallback = Callable[[str, str], bool]

CATASTROPHIC_PATTERNS = [
    re.compile(r"\brm\s+(-[a-zA-Z]*r[a-zA-Z]*\s+|--recursive\s+)*/(\s|$)"),
    re.compile(r"\bmkfs(\.\w+)?\b"),
    re.compile(r"\bdd\b.*\bof=/dev/"),
    re.compile(r":\(\)\s*\{\s*:\|:&\s*\}\s*;"),
    re.compile(r"\b(shutdown|reboot|halt|poweroff)\b"),
]

DESTRUCTIVE_PATTERNS = [
    re.compile(r"\brm\s+"),
    re.compile(r"\bgit\s+reset\s+--hard\b"),
    re.compile(r"\bgit\s+clean\s+-[a-zA-Z]*f"),
    re.compile(r"\bgit\s+push\s+.*--force\b"),
    re.compile(r"\biptables\b|\bufw\b|\bpfctl\b"),
]


class PolicyViolation(PermissionError):
    """Raised when an action violates workspace or safety boundaries."""


class HumanApprovalRequired(RuntimeError):
    """Raised when an action requires Human-in-the-Loop approval before proceeding."""

    def __init__(self, action_type: str, description: str) -> None:
        super().__init__(description)
        self.action_type = action_type
        self.description = description


class AutonomyPolicy:
    """Enforces workspace confinement, command safety, and HITL checkpoints."""

    def __init__(
        self,
        workspace_root: Path,
        allow_shell: bool = True,
        allow_web: bool = True,
        hitl_approval: bool = False,
        approval_callback: ApprovalCallback | None = None,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.allow_shell = allow_shell
        self.allow_web = allow_web
        self.hitl_approval = hitl_approval
        self.approval_callback = approval_callback
        self.approved_signatures: set[str] = set()

    def grant_once(self, signature: str) -> None:
        self.approved_signatures.add(signature)

    def resolve_workspace_path(self, raw_path: str) -> Path:
        if not raw_path or not raw_path.strip():
            return self.workspace_root
        candidate = Path(raw_path)
        resolved = (
            candidate.resolve()
            if candidate.is_absolute()
            else (self.workspace_root / candidate).resolve()
        )
        try:
            resolved.relative_to(self.workspace_root)
        except ValueError as exc:
            raise PolicyViolation(
                f"Access denied: '{raw_path}' resolves outside workspace '{self.workspace_root}'."
            ) from exc
        return resolved

    def _request_hitl(self, action_type: str, signature: str, description: str) -> None:
        if not self.hitl_approval or signature in self.approved_signatures:
            return
        if self.approval_callback is not None:
            if self.approval_callback(action_type, description):
                self.approved_signatures.add(signature)
                return
            raise PolicyViolation(f"Operator denied {action_type}: {description}")
        raise HumanApprovalRequired(action_type, description)

    def check_command(self, command: str) -> None:
        if not self.allow_shell:
            raise PolicyViolation("Shell execution is disabled.")
        stripped = command.strip()
        if not stripped:
            raise PolicyViolation("Empty shell command is not allowed.")
        for pattern in CATASTROPHIC_PATTERNS:
            if pattern.search(stripped):
                raise PolicyViolation(f"Blocked catastrophic command: {stripped}")
        for pattern in DESTRUCTIVE_PATTERNS:
            if pattern.search(stripped):
                self._request_hitl(
                    "shell_command",
                    f"cmd:{stripped}",
                    f"Execute high-impact command: `{stripped}`",
                )
                break

    def check_webhook(self, url: str) -> None:
        lower = url.strip().lower()
        if not (lower.startswith("http://") or lower.startswith("https://")):
            raise PolicyViolation("Webhook URL must start with http:// or https://")
        self._request_hitl(
            "outbound_webhook",
            f"webhook:{url}",
            f"Dispatch outbound webhook notification to {url}",
        )

    def check_web_access(self, url: str) -> None:
        if not self.allow_web:
            raise PolicyViolation("Web fetch is disabled.")
        lower = url.strip().lower()
        if not (lower.startswith("http://") or lower.startswith("https://")):
            raise PolicyViolation("Only http:// and https:// URLs are allowed.")


class LoopDetector:
    """Detects repetitive identical tool calls so the LLM self-corrects."""

    def __init__(self, window: int = 8, repeat_threshold: int = 3) -> None:
        self.history: deque[str] = deque(maxlen=window)
        self.repeat_threshold = repeat_threshold

    def record_and_check(self, tool_name: str, arguments: dict) -> bool:
        sig = f"{tool_name}:{json.dumps(arguments, sort_keys=True, default=str)}"
        self.history.append(sig)
        return self.history.count(sig) >= self.repeat_threshold

"""Workspace-confined filesystem and log inspection tools."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from aegis_secops.engine.policy import AutonomyPolicy
from aegis_secops.llm.base import ToolSchema
from aegis_secops.perception.perceptor import IGNORED_DIRS
from aegis_secops.tools.registry import ToolDefinition, ToolRegistry


def register_filesystem_tools(registry: ToolRegistry, policy: AutonomyPolicy) -> None:
    def read_file(args: dict[str, Any]) -> str:
        path = policy.resolve_workspace_path(str(args.get("path", "")))
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {args.get('path')}")
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(1, int(args.get("start_line") or 1))
        end = int(args.get("end_line") or min(len(lines), start + 299))
        selected = lines[start - 1 : end]
        numbered = [f"{i}: {line}" for i, line in enumerate(selected, start=start)]
        rel = path.relative_to(policy.workspace_root)
        return f"File: {rel} (lines {start}-{start + len(selected) - 1 if selected else start} of {len(lines)})\n" + "\n".join(numbered)

    def write_file(args: dict[str, Any]) -> str:
        raw_path = str(args.get("path", ""))
        content = str(args.get("content", ""))
        path = policy.resolve_workspace_path(raw_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} characters to {path.relative_to(policy.workspace_root)}."

    def edit_file(args: dict[str, Any]) -> str:
        raw_path = str(args.get("path", ""))
        old_text = str(args.get("old_text", ""))
        new_text = str(args.get("new_text", ""))
        if not old_text:
            raise ValueError("old_text must be non-empty.")
        path = policy.resolve_workspace_path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {raw_path}")
        original = path.read_text(encoding="utf-8")
        count = original.count(old_text)
        if count != 1:
            raise ValueError(f"old_text matched {count} times in {raw_path}; expected exactly 1.")
        path.write_text(original.replace(old_text, new_text, 1), encoding="utf-8")
        return f"Updated {path.relative_to(policy.workspace_root)}."

    def list_directory(args: dict[str, Any]) -> str:
        target = policy.resolve_workspace_path(str(args.get("path", ".")))
        if not target.is_dir():
            raise NotADirectoryError(f"Not a directory: {args.get('path')}")
        entries: list[str] = []
        for entry in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            if entry.name in IGNORED_DIRS:
                continue
            kind = "dir " if entry.is_dir() else "file"
            size = "-" if entry.is_dir() else str(entry.stat().st_size)
            entries.append(f"[{kind}] {entry.name} ({size} bytes)")
        return "\n".join(entries) if entries else "(empty directory)"

    def search_files(args: dict[str, Any]) -> str:
        pattern_str = str(args.get("pattern", ""))
        if not pattern_str:
            raise ValueError("pattern must be non-empty.")
        base = policy.resolve_workspace_path(str(args.get("path", ".")))
        regex = re.compile(pattern_str, re.IGNORECASE)
        candidates: list[Path] = []
        if base.is_file():
            candidates = [base]
        else:
            for root, dirs, files in os.walk(base):
                dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS)
                for fname in sorted(files):
                    candidates.append(Path(root) / fname)

        matches: list[str] = []
        for fp in candidates:
            try:
                if fp.stat().st_size > 512_000:
                    continue
                content = fp.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            rel = fp.relative_to(policy.workspace_root).as_posix()
            for lineno, line in enumerate(content.splitlines(), start=1):
                if regex.search(line):
                    matches.append(f"{rel}:{lineno}: {line.strip()[:180]}")
                    if len(matches) >= 60:
                        return "\n".join(matches) + "\n... (truncated at 60 matches)"
        return "\n".join(matches) if matches else "No matches found."

    registry.register(
        ToolDefinition(
            schema=ToolSchema(
                name="read_file",
                description="Read a workspace file (logs, configs, reports, or source files) by line range.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"},
                    },
                    "required": ["path"],
                },
            ),
            handler=read_file,
        )
    )
    registry.register(
        ToolDefinition(
            schema=ToolSchema(
                name="write_file",
                description="Write a file inside the workspace (e.g., incident reports, remediation scripts, hardened configs).",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
            ),
            handler=write_file,
        )
    )
    registry.register(
        ToolDefinition(
            schema=ToolSchema(
                name="edit_file",
                description="Replace an exact unique substring in a workspace file.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "old_text": {"type": "string"},
                        "new_text": {"type": "string"},
                    },
                    "required": ["path", "old_text", "new_text"],
                },
            ),
            handler=edit_file,
        )
    )
    registry.register(
        ToolDefinition(
            schema=ToolSchema(
                name="list_directory",
                description="List files and folders inside the workspace.",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": [],
                },
            ),
            handler=list_directory,
        )
    )
    registry.register(
        ToolDefinition(
            schema=ToolSchema(
                name="search_files",
                description="Search workspace logs, configs, and files using a case-insensitive regex.",
                parameters={
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "path": {"type": "string"},
                    },
                    "required": ["pattern"],
                },
            ),
            handler=search_files,
        )
    )

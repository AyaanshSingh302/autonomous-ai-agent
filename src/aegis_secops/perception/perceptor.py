"""Live workspace, log, and runtime environment perception."""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from aegis_secops.models import PerceptionSnapshot

IGNORED_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".venv",
    "venv",
    ".aegis",
    "dist",
    "build",
    "node_modules",
}

PROBED_BINARIES = ("git", "python3", "pytest", "docker", "curl", "rg", "jq")
LOG_EXTENSIONS = {".log", ".jsonl", ".syslog", ".csv"}


class EnvironmentPerceptor:
    """Observes workspace files, security logs, runtime binaries, git state, and file deltas."""

    def __init__(
        self,
        workspace: Path,
        max_indexed_files: int = 250,
        max_preview_files: int = 60,
    ) -> None:
        self.workspace = workspace.resolve()
        self.max_indexed_files = max_indexed_files
        self.max_preview_files = max_preview_files
        self._last_hashes: dict[str, str] | None = None

    def _run_git(self, args: list[str]) -> str | None:
        if not (self.workspace / ".git").exists():
            return None
        try:
            proc = subprocess.run(
                ["git", *args],
                cwd=self.workspace,
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            return proc.stdout.strip() if proc.returncode == 0 else None
        except Exception:
            return None

    def _fingerprint(self, path: Path) -> str:
        try:
            stat = path.stat()
            if stat.st_size <= 131_072:
                return f"{stat.st_size}:{hashlib.sha256(path.read_bytes()).hexdigest()[:12]}"
            return f"{stat.st_size}:{stat.st_mtime_ns}"
        except OSError:
            return "unreadable"

    def _is_log_or_alert(self, rel_path: str) -> bool:
        low = rel_path.lower()
        suffix = Path(rel_path).suffix.lower()
        return suffix in LOG_EXTENSIONS or any(
            kw in low for kw in ("log", "alert", "pfsense", "fortigate", "vapt", "audit", "siem")
        )

    def _scan_files(self) -> tuple[list[str], list[str], dict[str, str]]:
        rel_paths: list[str] = []
        log_files: list[str] = []
        hashes: dict[str, str] = {}

        for root, dirs, files in os.walk(self.workspace):
            dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS)
            root_path = Path(root)
            for fname in sorted(files):
                fpath = root_path / fname
                try:
                    rel = fpath.relative_to(self.workspace).as_posix()
                except ValueError:
                    continue
                rel_paths.append(rel)
                hashes[rel] = self._fingerprint(fpath)
                if self._is_log_or_alert(rel):
                    log_files.append(rel)
                if len(rel_paths) >= self.max_indexed_files:
                    return rel_paths, log_files, hashes
        return rel_paths, log_files, hashes

    def _compute_deltas(self, current: dict[str, str]) -> list[str]:
        if self._last_hashes is None:
            return []
        changes: list[str] = []
        prev = self._last_hashes
        for p, sig in current.items():
            if p not in prev:
                changes.append(f"created: {p}")
            elif prev[p] != sig:
                changes.append(f"modified: {p}")
        for p in prev:
            if p not in current:
                changes.append(f"deleted: {p}")
        return changes

    def perceive(self) -> PerceptionSnapshot:
        rel_paths, log_files, current_hashes = self._scan_files()
        deltas = self._compute_deltas(current_hashes)
        self._last_hashes = current_hashes

        available_bins = [b for b in PROBED_BINARIES if shutil.which(b)]
        return PerceptionSnapshot(
            timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            workspace_root=str(self.workspace),
            os_info=f"{platform.system()} {platform.release()} ({platform.machine()})",
            python_version=sys.version.split()[0],
            available_binaries=available_bins,
            git_branch=self._run_git(["rev-parse", "--abbrev-ref", "HEAD"]),
            git_status=self._run_git(["status", "--short"]) or None,
            file_count=len(rel_paths),
            files_preview=rel_paths[: self.max_preview_files],
            log_files=log_files[:30],
            file_hashes=current_hashes,
            changed_since_last=deltas,
        )

"""Configuration and .env loading for Aegis SecOps Agent."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

ProviderName = Literal["openai", "gemini", "anthropic", "openai_compatible"]

DEFAULT_MODELS: dict[str, str] = {
    "openai": "gpt-4o",
    "gemini": "gemini-2.5-flash",
    "anthropic": "claude-sonnet-4-20250514",
    "openai_compatible": "qwen2.5-coder",
}


def load_dotenv_file(env_path: Path) -> dict[str, str]:
    """Parse a .env file into a dict without mutating global environment."""
    parsed: dict[str, str] = {}
    if not env_path.is_file():
        return parsed
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            parsed[key] = value
    return parsed


def _parse_bool(val: str | None, default: bool) -> bool:
    if val is None or val.strip() == "":
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(val: str | None, default: int) -> int:
    if val is None or val.strip() == "":
        return default
    return int(val.strip())


def _parse_float(val: str | None, default: float) -> float:
    if val is None or val.strip() == "":
        return default
    return float(val.strip())


@dataclass
class AegisConfig:
    """Runtime settings for LLM reasoning, Hybrid RAG, HITL, and integrations."""

    provider: ProviderName = "openai"
    model: str = ""
    api_key: str = ""
    base_url: str = ""
    embedding_model: str = ""
    workspace: Path = field(default_factory=Path.cwd)
    kb_dir: Path | None = None
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_collection: str = "aegis_knowledge"
    webhook_url: str = ""
    max_steps: int = 20
    temperature: float = 0.2
    request_timeout_s: float = 90.0
    shell_timeout_s: int = 45
    allow_shell: bool = True
    allow_web: bool = True
    hitl_approval: bool = False
    state_dir: Path | None = None

    @classmethod
    def from_env(
        cls,
        workspace: Path | None = None,
        kb_dir: Path | None = None,
        provider_override: str | None = None,
        model_override: str | None = None,
        base_url_override: str | None = None,
        max_steps_override: int | None = None,
    ) -> "AegisConfig":
        ws = (workspace or Path(os.environ.get("AEGIS_WORKSPACE", "."))).resolve()
        env_values: dict[str, str] = {}
        for candidate in (Path.cwd() / ".env", ws / ".env"):
            env_values.update(load_dotenv_file(candidate))

        def get_var(name: str, default: str = "") -> str:
            return os.environ.get(name) or env_values.get(name, default)

        raw_provider = (
            provider_override or get_var("AEGIS_PROVIDER", "openai")
        ).strip().lower()
        if raw_provider not in DEFAULT_MODELS:
            raise ValueError(
                f"Unsupported provider '{raw_provider}'. Choose from: {', '.join(DEFAULT_MODELS)}."
            )
        provider: ProviderName = raw_provider  # type: ignore[assignment]
        model = (
            model_override or get_var("AEGIS_MODEL") or DEFAULT_MODELS[provider]
        ).strip()
        base_url = (base_url_override or get_var("AEGIS_BASE_URL")).strip()

        key_map = {
            "openai": get_var("OPENAI_API_KEY") or get_var("AEGIS_API_KEY"),
            "gemini": get_var("GEMINI_API_KEY") or get_var("GOOGLE_API_KEY") or get_var("AEGIS_API_KEY"),
            "anthropic": get_var("ANTHROPIC_API_KEY") or get_var("AEGIS_API_KEY"),
            "openai_compatible": get_var("OPENAI_API_KEY") or get_var("AEGIS_API_KEY") or "local-key",
        }
        api_key = key_map[provider].strip()

        resolved_kb = kb_dir
        if resolved_kb is None:
            kb_env = get_var("AEGIS_KB_DIR")
            if kb_env:
                resolved_kb = Path(kb_env).resolve()
            elif (ws / "knowledge_base").is_dir():
                resolved_kb = (ws / "knowledge_base").resolve()
            elif (Path.cwd() / "knowledge_base").is_dir():
                resolved_kb = (Path.cwd() / "knowledge_base").resolve()

        return cls(
            provider=provider,
            model=model,
            api_key=api_key,
            base_url=base_url,
            embedding_model=get_var("AEGIS_EMBEDDING_MODEL").strip(),
            workspace=ws,
            kb_dir=resolved_kb,
            qdrant_url=get_var("QDRANT_URL").strip(),
            qdrant_api_key=get_var("QDRANT_API_KEY").strip(),
            qdrant_collection=get_var("QDRANT_COLLECTION", "aegis_knowledge").strip(),
            webhook_url=get_var("AEGIS_WEBHOOK_URL").strip(),
            max_steps=(
                max_steps_override
                if max_steps_override is not None
                else _parse_int(get_var("AEGIS_MAX_STEPS"), 20)
            ),
            temperature=_parse_float(get_var("AEGIS_TEMPERATURE"), 0.2),
            allow_shell=_parse_bool(get_var("AEGIS_ALLOW_SHELL"), True),
            allow_web=_parse_bool(get_var("AEGIS_ALLOW_WEB"), True),
            hitl_approval=_parse_bool(get_var("AEGIS_HITL_APPROVAL"), False),
            state_dir=ws / ".aegis",
        )

    def validate(self) -> None:
        if self.max_steps < 1:
            raise ValueError("max_steps must be at least 1.")
        if not self.workspace.exists():
            raise ValueError(f"Workspace path does not exist: {self.workspace}")
        if self.provider == "openai_compatible":
            if not self.base_url:
                raise ValueError(
                    "AEGIS_BASE_URL is required for provider 'openai_compatible' (e.g. http://localhost:11434/v1)."
                )
        elif not self.api_key:
            env_name = {
                "openai": "OPENAI_API_KEY",
                "gemini": "GEMINI_API_KEY",
                "anthropic": "ANTHROPIC_API_KEY",
            }[self.provider]
            raise ValueError(
                f"Missing API key for provider '{self.provider}'. Set {env_name} in environment or .env."
            )

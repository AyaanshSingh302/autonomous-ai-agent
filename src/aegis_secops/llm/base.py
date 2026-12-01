"""Base protocols, shared HTTP JSON transport, and tool schemas."""

from __future__ import annotations

import hashlib
import json
import math
import re
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol

from aegis_secops.models import LLMMessage, LLMResponse

TOKEN_RE = re.compile(r"[a-z0-9_.-]+")


class LLMError(RuntimeError):
    """Raised when an LLM or embedding API call fails."""


@dataclass(frozen=True)
class ToolSchema:
    """JSON Schema definition of a tool exposed to the LLM."""

    name: str
    description: str
    parameters: dict[str, Any]


class LLMProvider(Protocol):
    """Protocol implemented by all chat/tool-calling LLM backends."""

    def generate(
        self,
        messages: list[LLMMessage],
        tools: list[ToolSchema],
        temperature: float = 0.2,
    ) -> LLMResponse:
        """Send messages and tools to the LLM and return normalized output."""


class EmbeddingProvider(Protocol):
    """Protocol implemented by dense vector embedding backends."""

    @property
    def dimension(self) -> int:
        """Embedding vector dimension."""

    def embed(self, text: str) -> list[float]:
        """Compute normalized embedding vector for text."""


class LocalFeatureEmbedder:
    """Deterministic zero-dependency feature-hashing embedder for offline/fallback vector search."""

    def __init__(self, dim: int = 256) -> None:
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        normalized = text.lower().strip()
        if not normalized:
            return vec

        tokens = TOKEN_RE.findall(normalized)
        features: list[tuple[str, float]] = [(tok, 1.0) for tok in tokens]
        for tok in tokens:
            if len(tok) >= 3:
                for idx in range(len(tok) - 2):
                    features.append((f"tri:{tok[idx : idx + 3]}", 0.5))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "big") % self._dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm > 0.0 else vec


def build_ssl_context() -> ssl.SSLContext:
    try:
        import certifi  # type: ignore

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def request_json(
    method: str,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any] | None = None,
    timeout_s: float = 90.0,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Perform HTTP JSON request with exponential backoff on transient failures."""
    encoded = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = {"Content-Type": "application/json", **headers}
    ssl_ctx = build_ssl_context()

    last_error: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(
            url, data=encoded, headers=req_headers, method=method.upper()
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s, context=ssl_ctx) as resp:
                raw = resp.read().decode("utf-8")
            if not raw.strip():
                return {}
            data = json.loads(raw)
            return data if isinstance(data, dict) else {"data": data}
        except urllib.error.HTTPError as exc:
            body_text = exc.read().decode("utf-8", errors="replace")
            last_error = LLMError(f"HTTP {exc.code} from {url}: {body_text[:600]}")
            if exc.code in {429, 500, 502, 503, 504} and attempt < max_retries - 1:
                time.sleep(1.5 * (2**attempt))
                continue
            raise last_error from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = LLMError(f"Network error calling {url}: {exc}")
            if attempt < max_retries - 1:
                time.sleep(1.5 * (2**attempt))
                continue
            raise last_error from exc
        except json.JSONDecodeError as exc:
            raise LLMError(f"Invalid JSON from {url}: {exc}") from exc

    raise last_error or LLMError("Unknown HTTP JSON error.")

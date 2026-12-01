"""Google Gemini generateContent and embedContent clients."""

from __future__ import annotations

import json
import math
import uuid
from typing import Any

from aegis_secops.llm.base import LLMError, ToolSchema, request_json
from aegis_secops.models import LLMMessage, LLMResponse, TokenUsage, ToolCall


class GeminiClient:
    """Calls Gemini REST generateContent endpoint with native function calling."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_s: float = 90.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = (
            base_url or "https://generativelanguage.googleapis.com/v1beta"
        ).rstrip("/")
        self.timeout_s = timeout_s

    def _convert_messages(
        self, messages: list[LLMMessage]
    ) -> tuple[str | None, list[dict[str, Any]]]:
        system_chunks: list[str] = []
        contents: list[dict[str, Any]] = []

        for msg in messages:
            if msg.role == "system":
                if msg.content:
                    system_chunks.append(msg.content)
                continue
            if msg.role == "user":
                contents.append({"role": "user", "parts": [{"text": msg.content}]})
                continue
            if msg.role == "assistant":
                parts: list[dict[str, Any]] = []
                if msg.content:
                    parts.append({"text": msg.content})
                for tc in msg.tool_calls:
                    part: dict[str, Any] = {
                        "functionCall": {"name": tc.name, "args": tc.arguments}
                    }
                    if "thoughtSignature" in tc.metadata:
                        part["thoughtSignature"] = tc.metadata["thoughtSignature"]
                    parts.append(part)
                if parts:
                    contents.append({"role": "model", "parts": parts})
                continue
            if msg.role == "tool":
                resp_part = {
                    "functionResponse": {
                        "name": msg.name or "tool",
                        "response": {"result": msg.content},
                    }
                }
                if contents and contents[-1]["role"] == "user" and any(
                    "functionResponse" in p for p in contents[-1]["parts"]
                ):
                    contents[-1]["parts"].append(resp_part)
                else:
                    contents.append({"role": "user", "parts": [resp_part]})

        return ("\n\n".join(system_chunks) if system_chunks else None), contents

    def generate(
        self,
        messages: list[LLMMessage],
        tools: list[ToolSchema],
        temperature: float = 0.2,
    ) -> LLMResponse:
        system_instruction, contents = self._convert_messages(messages)
        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"temperature": temperature},
        }
        if system_instruction:
            payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}
        if tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.parameters,
                        }
                        for t in tools
                    ]
                }
            ]

        data = request_json(
            "POST",
            f"{self.base_url}/models/{self.model}:generateContent",
            headers={"x-goog-api-key": self.api_key},
            payload=payload,
            timeout_s=self.timeout_s,
        )

        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMError(f"Gemini returned no candidates: {json.dumps(data)[:400]}")

        candidate = candidates[0]
        parts = (candidate.get("content") or {}).get("parts") or []
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        for part in parts:
            if part.get("text"):
                text_parts.append(part["text"])
            if "functionCall" in part:
                fc = part["functionCall"]
                meta = {}
                if "thoughtSignature" in part:
                    meta["thoughtSignature"] = part["thoughtSignature"]
                tool_calls.append(
                    ToolCall(
                        id=f"gemini_{uuid.uuid4().hex[:10]}",
                        name=fc.get("name") or "",
                        arguments=dict(fc.get("args") or {}),
                        metadata=meta,
                    )
                )

        usage_raw = data.get("usageMetadata") or {}
        return LLMResponse(
            content="\n".join(text_parts),
            tool_calls=tool_calls,
            usage=TokenUsage(
                prompt_tokens=int(usage_raw.get("promptTokenCount", 0)),
                completion_tokens=int(usage_raw.get("candidatesTokenCount", 0)),
                total_tokens=int(usage_raw.get("totalTokenCount", 0)),
            ),
            stop_reason=str(candidate.get("finishReason") or ""),
        )


class GeminiEmbeddingClient:
    """Computes dense embeddings via Gemini embedContent API."""

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-004",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        dim: int = 768,
        timeout_s: float = 45.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = (
            base_url or "https://generativelanguage.googleapis.com/v1beta"
        ).rstrip("/")
        self._dim = dim
        self.timeout_s = timeout_s

    @property
    def dimension(self) -> int:
        return self._dim

    def embed(self, text: str) -> list[float]:
        data = request_json(
            "POST",
            f"{self.base_url}/models/{self.model}:embedContent",
            headers={"x-goog-api-key": self.api_key},
            payload={"content": {"parts": [{"text": text}]}},
            timeout_s=self.timeout_s,
        )
        values = (data.get("embedding") or {}).get("values") or []
        if not values:
            raise LLMError("Gemini embedContent returned empty vector.")
        vec = [float(x) for x in values]
        self._dim = len(vec)
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm > 0.0 else vec

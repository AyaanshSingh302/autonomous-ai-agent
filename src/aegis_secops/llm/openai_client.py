"""OpenAI and OpenAI-compatible Chat Completions + Embeddings clients."""

from __future__ import annotations

import json
import math
from typing import Any

from aegis_secops.llm.base import LLMError, ToolSchema, request_json
from aegis_secops.models import LLMMessage, LLMResponse, TokenUsage, ToolCall


class OpenAIClient:
    """Calls OpenAI or compatible /chat/completions endpoints."""

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        timeout_s: float = 90.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
        self.timeout_s = timeout_s

    def _serialize_messages(self, messages: list[LLMMessage]) -> list[dict[str, Any]]:
        serialized: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "tool":
                serialized.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.tool_call_id or "",
                        "content": msg.content,
                    }
                )
            elif msg.role == "assistant" and msg.tool_calls:
                serialized.append(
                    {
                        "role": "assistant",
                        "content": msg.content or None,
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": json.dumps(tc.arguments),
                                },
                            }
                            for tc in msg.tool_calls
                        ],
                    }
                )
            else:
                serialized.append({"role": msg.role, "content": msg.content})
        return serialized

    def _serialize_tools(self, tools: list[ToolSchema]) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in tools
        ]

    def generate(
        self,
        messages: list[LLMMessage],
        tools: list[ToolSchema],
        temperature: float = 0.2,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._serialize_messages(messages),
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = self._serialize_tools(tools)
            payload["tool_choice"] = "auto"

        data = request_json(
            "POST",
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            payload=payload,
            timeout_s=self.timeout_s,
        )

        choices = data.get("choices") or []
        if not choices:
            raise LLMError("OpenAI response contained no choices.")

        choice = choices[0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        raw_calls = message.get("tool_calls") or []

        parsed_calls: list[ToolCall] = []
        for idx, raw_call in enumerate(raw_calls):
            fn = raw_call.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                args = {"_raw_arguments": raw_args}
            parsed_calls.append(
                ToolCall(
                    id=raw_call.get("id") or f"call_{idx}",
                    name=fn.get("name") or "",
                    arguments=args if isinstance(args, dict) else {"value": args},
                )
            )

        usage_raw = data.get("usage") or {}
        return LLMResponse(
            content=content,
            tool_calls=parsed_calls,
            usage=TokenUsage(
                prompt_tokens=int(usage_raw.get("prompt_tokens", 0)),
                completion_tokens=int(usage_raw.get("completion_tokens", 0)),
                total_tokens=int(usage_raw.get("total_tokens", 0)),
            ),
            stop_reason=str(choice.get("finish_reason") or ""),
        )


class OpenAIEmbeddingClient:
    """Computes dense embeddings via OpenAI /embeddings API."""

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        base_url: str = "https://api.openai.com/v1",
        dim: int = 1536,
        timeout_s: float = 45.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
        self._dim = dim
        self.timeout_s = timeout_s

    @property
    def dimension(self) -> int:
        return self._dim

    def embed(self, text: str) -> list[float]:
        data = request_json(
            "POST",
            f"{self.base_url}/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}"},
            payload={"model": self.model, "input": text},
            timeout_s=self.timeout_s,
        )
        items = data.get("data") or []
        if not items:
            raise LLMError("Embeddings endpoint returned empty data.")
        vec = [float(x) for x in items[0]["embedding"]]
        self._dim = len(vec)
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm > 0.0 else vec

"""Anthropic Messages API client with native tool use."""

from __future__ import annotations

from typing import Any

from aegis_secops.llm.base import LLMError, ToolSchema, request_json
from aegis_secops.models import LLMMessage, LLMResponse, TokenUsage, ToolCall


class AnthropicClient:
    """Calls Anthropic /v1/messages endpoint."""

    def __init__(
        self,
        api_key: str,
        model: str = "claude-sonnet-4-20250514",
        base_url: str = "https://api.anthropic.com/v1",
        timeout_s: float = 90.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = (base_url or "https://api.anthropic.com/v1").rstrip("/")
        self.timeout_s = timeout_s

    def _convert_messages(
        self, messages: list[LLMMessage]
    ) -> tuple[str | None, list[dict[str, Any]]]:
        system_chunks: list[str] = []
        converted: list[dict[str, Any]] = []

        for msg in messages:
            if msg.role == "system":
                if msg.content:
                    system_chunks.append(msg.content)
                continue
            if msg.role == "user":
                converted.append({"role": "user", "content": msg.content})
                continue
            if msg.role == "assistant":
                blocks: list[dict[str, Any]] = []
                if msg.content:
                    blocks.append({"type": "text", "text": msg.content})
                for tc in msg.tool_calls:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.arguments,
                        }
                    )
                if blocks:
                    converted.append({"role": "assistant", "content": blocks})
                continue
            if msg.role == "tool":
                result_block = {
                    "type": "tool_result",
                    "tool_use_id": msg.tool_call_id or "",
                    "content": msg.content,
                }
                if (
                    converted
                    and converted[-1]["role"] == "user"
                    and isinstance(converted[-1]["content"], list)
                ):
                    converted[-1]["content"].append(result_block)
                else:
                    converted.append({"role": "user", "content": [result_block]})

        return ("\n\n".join(system_chunks) if system_chunks else None), converted

    def generate(
        self,
        messages: list[LLMMessage],
        tools: list[ToolSchema],
        temperature: float = 0.2,
    ) -> LLMResponse:
        system_prompt, converted = self._convert_messages(messages)
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 4096,
            "temperature": temperature,
            "messages": converted,
        }
        if system_prompt:
            payload["system"] = system_prompt
        if tools:
            payload["tools"] = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters,
                }
                for t in tools
            ]

        data = request_json(
            "POST",
            f"{self.base_url}/messages",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            },
            payload=payload,
            timeout_s=self.timeout_s,
        )

        blocks = data.get("content") or []
        if not blocks:
            raise LLMError("Anthropic response contained no content blocks.")

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in blocks:
            if block.get("type") == "text":
                text_parts.append(block.get("text") or "")
            elif block.get("type") == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=block.get("id") or "",
                        name=block.get("name") or "",
                        arguments=dict(block.get("input") or {}),
                    )
                )

        usage_raw = data.get("usage") or {}
        pt = int(usage_raw.get("input_tokens", 0))
        ct = int(usage_raw.get("output_tokens", 0))
        return LLMResponse(
            content="\n".join(text_parts),
            tool_calls=tool_calls,
            usage=TokenUsage(prompt_tokens=pt, completion_tokens=ct, total_tokens=pt + ct),
            stop_reason=str(data.get("stop_reason") or ""),
        )

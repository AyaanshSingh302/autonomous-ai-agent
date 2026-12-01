"""HTTP observation and outbound webhook integration tools."""

from __future__ import annotations

import urllib.request
from html.parser import HTMLParser
from typing import Any

from aegis_secops.engine.policy import AutonomyPolicy
from aegis_secops.llm.base import ToolSchema, build_ssl_context, request_json
from aegis_secops.tools.registry import ToolDefinition, ToolRegistry


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"script", "style", "noscript"}:
            self._skip += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "noscript"} and self._skip > 0:
            self._skip -= 1

    def handle_data(self, data: str) -> None:
        if self._skip == 0:
            cleaned = " ".join(data.split())
            if cleaned:
                self._parts.append(cleaned)

    def text(self) -> str:
        return "\n".join(self._parts)


def register_integration_tools(
    registry: ToolRegistry,
    policy: AutonomyPolicy,
    default_webhook_url: str = "",
) -> None:
    def fetch_url(args: dict[str, Any]) -> str:
        url = str(args.get("url", "")).strip()
        policy.check_web_access(url)
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "AegisSecOpsAgent/0.2"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=20, context=build_ssl_context()) as resp:
            status = getattr(resp, "status", 200)
            ctype = resp.headers.get("Content-Type", "")
            raw = resp.read(256_000).decode("utf-8", errors="replace")

        if "html" in ctype.lower():
            parser = _HTMLTextExtractor()
            parser.feed(raw)
            body = parser.text()
        else:
            body = raw
        return f"HTTP {status} ({ctype})\n\n{body[:10_000]}"

    def dispatch_webhook(args: dict[str, Any]) -> str:
        url = str(args.get("url") or default_webhook_url).strip()
        if not url:
            raise ValueError("No webhook URL provided and AEGIS_WEBHOOK_URL is not configured.")
        policy.check_webhook(url)
        payload = {
            "source": "aegis-secops-agent",
            "event_type": str(args.get("event_type", "secops_assessment")),
            "severity": str(args.get("severity", "info")),
            "summary": str(args.get("summary", "")),
            "details": args.get("details") or {},
        }
        resp = request_json("POST", url, headers={}, payload=payload, timeout_s=15.0, max_retries=2)
        return f"Webhook delivered to {url}. Response: {resp}"

    if policy.allow_web:
        registry.register(
            ToolDefinition(
                schema=ToolSchema(
                    name="fetch_url",
                    description="Fetch a public HTTP/HTTPS advisory, API endpoint, or documentation URL.",
                    parameters={
                        "type": "object",
                        "properties": {"url": {"type": "string"}},
                        "required": ["url"],
                    },
                ),
                handler=fetch_url,
            )
        )

    registry.register(
        ToolDefinition(
            schema=ToolSchema(
                name="dispatch_webhook",
                description="Send a structured JSON alert or audit report to an n8n, Slack, or SOAR webhook.",
                parameters={
                    "type": "object",
                    "properties": {
                        "url": {"type": "string", "description": "Optional webhook URL (uses AEGIS_WEBHOOK_URL if omitted)."},
                        "event_type": {"type": "string"},
                        "severity": {"type": "string", "enum": ["critical", "high", "medium", "low", "info"]},
                        "summary": {"type": "string"},
                        "details": {"type": "object"},
                    },
                    "required": ["event_type", "severity", "summary"],
                },
            ),
            handler=dispatch_webhook,
        )
    )

"""Tests for REST/Webhook API service and MCP JSON-RPC 2.0 server."""

from __future__ import annotations

import json
from pathlib import Path

from aegis_secops.api.app import AegisAPIService
from aegis_secops.config import AegisConfig
from aegis_secops.llm.base import ToolSchema
from aegis_secops.mcp_server import AegisMCPServer
from aegis_secops.models import LLMMessage, LLMResponse, ToolCall


class StubWebhookLLM:
    def generate(
        self,
        messages: list[LLMMessage],
        tools: list[ToolSchema],
        temperature: float = 0.2,
    ) -> LLMResponse:
        return LLMResponse(
            content="Completing webhook triage.",
            tool_calls=[
                ToolCall(
                    id="w1",
                    name="submit_structured_findings",
                    arguments={
                        "severity": "medium",
                        "category": "webhook_alert",
                        "summary": "Triaged incoming firewall webhook alert.",
                        "verification_evidence": "Evaluated webhook payload.",
                    },
                )
            ],
        )


def test_api_service_health_rag_and_webhook(tmp_path: Path) -> None:
    kb_dir = Path(__file__).resolve().parents[1] / "knowledge_base"
    cfg = AegisConfig(
        provider="openai",
        model="gpt-4o",
        api_key="test-key",
        workspace=tmp_path,
        kb_dir=kb_dir,
        state_dir=tmp_path / ".aegis",
    )
    svc = AegisAPIService(cfg, llm=StubWebhookLLM())

    health = svc.health()
    assert health["status"] == "ok"
    assert health["rag_chunks"] >= 3

    rag_res = svc.rag_query({"query": "ISO 27001 A.8.15 logging", "top_k": 2})
    assert len(rag_res["results"]) >= 1

    wh_res = svc.ingest_webhook(
        {"source": "fortigate", "event": "wan_ssh_probe", "src_ip": "185.220.101.44"}
    )
    assert wh_res["status"] == "completed"
    assert wh_res["findings"]["category"] == "webhook_alert"


def test_mcp_server_protocol(tmp_path: Path) -> None:
    (tmp_path / "sample.log").write_text("alert: test\n", encoding="utf-8")
    server = AegisMCPServer(workspace=tmp_path)

    init_resp = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_resp and init_resp["result"]["serverInfo"]["name"] == "aegis-secops-mcp"

    list_resp = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tool_names = [t["name"] for t in list_resp["result"]["tools"]]  # type: ignore[index]
    assert "hybrid_rag_search" in tool_names
    assert "perceive_environment" in tool_names

    call_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "read_workspace_file", "arguments": {"path": "sample.log"}},
        }
    )
    text = call_resp["result"]["content"][0]["text"]  # type: ignore[index]
    assert "alert: test" in text

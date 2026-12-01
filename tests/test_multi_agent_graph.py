"""Integration tests for StateGraph multi-agent routing, HITL resume, and LLM clients."""

from __future__ import annotations

from pathlib import Path

from aegis_secops.config import AegisConfig
from aegis_secops.engine.agent import AegisMultiAgentOrchestrator
from aegis_secops.llm.anthropic_client import AnthropicClient
from aegis_secops.llm.base import ToolSchema
from aegis_secops.llm.gemini_client import GeminiClient
from aegis_secops.llm.openai_client import OpenAIClient
from aegis_secops.models import LLMMessage, LLMResponse, TokenUsage, ToolCall


class ScriptedLLM:
    """Deterministic LLM test double scoped strictly to unit/integration tests."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)

    def generate(
        self,
        messages: list[LLMMessage],
        tools: list[ToolSchema],
        temperature: float = 0.2,
    ) -> LLMResponse:
        if not self._responses:
            return LLMResponse(content="Done.", tool_calls=[])
        return self._responses.pop(0)


def test_multi_agent_stategraph_routing_and_structured_output(tmp_path: Path) -> None:
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "auth.log").write_text(
        "Accepted password for svc_backup from 198.51.100.77\n", encoding="utf-8"
    )
    kb_dir = Path(__file__).resolve().parents[1] / "knowledge_base"

    llm = ScriptedLLM(
        [
            # Turn 1 (supervisor): plan & route to soc_analyst
            LLMResponse(
                content="Routing to SOC analyst to inspect auth logs.",
                tool_calls=[
                    ToolCall(
                        id="t1",
                        name="update_plan",
                        arguments={
                            "steps": [
                                {"id": "1", "title": "Inspect auth.log", "owner": "soc_analyst", "status": "in_progress"},
                                {"id": "2", "title": "Map DPDP/ISO controls", "owner": "grc_rag", "status": "pending"},
                                {"id": "3", "title": "Write report", "owner": "report_automation", "status": "pending"},
                            ]
                        },
                    ),
                    ToolCall(
                        id="t2",
                        name="route_to_specialist",
                        arguments={"specialist": "soc_analyst", "reason": "Investigate logs/auth.log"},
                    ),
                ],
                usage=TokenUsage(total_tokens=100),
            ),
            # Turn 2 (soc_analyst): read log & route to grc_rag
            LLMResponse(
                content="Reading logs/auth.log and handing off to GRC RAG.",
                tool_calls=[
                    ToolCall(id="t3", name="read_file", arguments={"path": "logs/auth.log"}),
                    ToolCall(
                        id="t4",
                        name="route_to_specialist",
                        arguments={"specialist": "grc_rag", "reason": "Map to DPDP & ISO controls"},
                    ),
                ],
                usage=TokenUsage(total_tokens=120),
            ),
            # Turn 3 (grc_rag): query Hybrid RAG & route to report_automation
            LLMResponse(
                content="Querying compliance KB and routing to report automation.",
                tool_calls=[
                    ToolCall(id="t5", name="rag_search", arguments={"query": "DPDP Act breach notification ISO A.8.16"}),
                    ToolCall(
                        id="t6",
                        name="route_to_specialist",
                        arguments={"specialist": "report_automation", "reason": "Author report and finalize"},
                    ),
                ],
                usage=TokenUsage(total_tokens=140),
            ),
            # Turn 4 (report_automation): write report & submit structured findings
            LLMResponse(
                content="Writing incident report and submitting structured findings.",
                tool_calls=[
                    ToolCall(
                        id="t7",
                        name="write_file",
                        arguments={
                            "path": "reports/incident_summary.md",
                            "content": "# Incident Report\nSuspicious login from 198.51.100.77 for svc_backup.\n",
                        },
                    ),
                    ToolCall(
                        id="t8",
                        name="submit_structured_findings",
                        arguments={
                            "severity": "high",
                            "category": "unauthorized_access",
                            "summary": "Detected suspicious svc_backup login from 198.51.100.77.",
                            "affected_assets": ["fw-edge-01"],
                            "indicators": ["198.51.100.77", "svc_backup"],
                            "compliance_mappings": ["DPDP Section 8(6)", "ISO 27001 A.8.16"],
                            "recommended_actions": ["Block 198.51.100.77", "Rotate svc_backup credentials"],
                            "verification_evidence": "Inspected logs/auth.log and wrote reports/incident_summary.md.",
                            "report_path": "reports/incident_summary.md",
                        },
                    ),
                ],
                usage=TokenUsage(total_tokens=160),
            ),
        ]
    )

    cfg = AegisConfig(
        provider="openai",
        model="gpt-4o",
        api_key="test-key",
        workspace=tmp_path,
        kb_dir=kb_dir,
        state_dir=tmp_path / ".aegis",
    )
    orch = AegisMultiAgentOrchestrator(config=cfg, llm=llm)
    res = orch.run("Triage auth.log, map compliance controls, and generate an incident report.")

    assert res.status == "completed"
    assert res.route_history == ["supervisor", "soc_analyst", "grc_rag", "report_automation"]
    assert res.findings.severity == "high"
    assert "198.51.100.77" in res.findings.indicators
    assert (tmp_path / "reports" / "incident_summary.md").is_file()
    assert res.total_tokens == 520


def test_hitl_pause_and_resume(tmp_path: Path) -> None:
    (tmp_path / "stale.log").write_text("old\n", encoding="utf-8")
    llm = ScriptedLLM(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="s1",
                        name="route_to_specialist",
                        arguments={"specialist": "soc_analyst", "reason": "Clean stale file"},
                    )
                ]
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(id="s2", name="run_command", arguments={"command": "rm stale.log"})
                ]
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="s3",
                        name="submit_structured_findings",
                        arguments={
                            "severity": "low",
                            "category": "housekeeping",
                            "summary": "Removed stale.log after operator approval.",
                            "verification_evidence": "rm stale.log exited 0.",
                        },
                    )
                ]
            ),
        ]
    )

    cfg = AegisConfig(
        provider="openai",
        model="gpt-4o",
        api_key="test-key",
        workspace=tmp_path,
        hitl_approval=True,
        state_dir=tmp_path / ".aegis",
    )
    orch = AegisMultiAgentOrchestrator(config=cfg, llm=llm)
    paused = orch.run("Delete stale.log safely with approval.")
    assert paused.status == "awaiting_approval"
    assert (tmp_path / "stale.log").exists()

    resumed = orch.resume(paused.run_id, approved=True)
    assert resumed.status == "completed"
    assert not (tmp_path / "stale.log").exists()


def test_provider_message_serialization() -> None:
    msgs = [
        LLMMessage(role="system", content="sys"),
        LLMMessage(role="user", content="goal"),
        LLMMessage(
            role="assistant",
            content="checking",
            tool_calls=[ToolCall(id="c1", name="rag_search", arguments={"query": "iso"})],
        ),
        LLMMessage(role="tool", name="rag_search", tool_call_id="c1", content="match"),
    ]
    assert OpenAIClient("k", "m")._serialize_messages(msgs)[2]["tool_calls"][0]["function"]["name"] == "rag_search"
    _, gem_contents = GeminiClient("k", "m")._convert_messages(msgs)
    assert gem_contents[1]["parts"][1]["functionCall"]["name"] == "rag_search"
    _, ant_msgs = AnthropicClient("k", "m")._convert_messages(msgs)
    assert ant_msgs[1]["content"][1]["type"] == "tool_use"

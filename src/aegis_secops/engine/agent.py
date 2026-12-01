"""Multi-agent StateGraph orchestrator with HITL interrupt/resume and traces."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from aegis_secops.config import AegisConfig
from aegis_secops.engine.policy import ApprovalCallback, AutonomyPolicy, LoopDetector
from aegis_secops.engine.prompts import build_initial_goal_prompt, build_role_system_prompt
from aegis_secops.llm.base import LLMProvider
from aegis_secops.llm.factory import create_embedding_provider, create_llm_provider
from aegis_secops.memory.store import MemoryStore, RunCheckpointStore
from aegis_secops.models import (
    LLMMessage,
    PendingApproval,
    PlanStep,
    RunStatus,
    StructuredFindings,
    ToolCall,
    WorkflowRunResult,
)
from aegis_secops.orchestration.graph import END, StateGraph
from aegis_secops.perception.perceptor import EnvironmentPerceptor
from aegis_secops.rag.pipeline import HybridRAGPipeline, QdrantBackend
from aegis_secops.tools.filesystem import register_filesystem_tools
from aegis_secops.tools.planning import WorkflowCognitiveState, register_rag_and_cognitive_tools
from aegis_secops.tools.registry import ToolRegistry
from aegis_secops.tools.shell import register_shell_tool
from aegis_secops.tools.web import register_integration_tools

EventCallback = Callable[[str, dict[str, Any]], None]

MUTATING_TOOLS = {"write_file", "edit_file", "run_command", "rag_ingest_file"}

ROLE_TOOL_SETS: dict[str, list[str]] = {
    "supervisor": [
        "update_plan",
        "route_to_specialist",
        "perceive_environment",
        "recall_memory",
        "rag_search",
        "list_directory",
        "read_file",
        "submit_structured_findings",
    ],
    "soc_analyst": [
        "list_directory",
        "read_file",
        "search_files",
        "write_file",
        "edit_file",
        "run_command",
        "perceive_environment",
        "fetch_url",
        "update_plan",
        "save_memory",
        "route_to_specialist",
        "submit_structured_findings",
    ],
    "grc_rag": [
        "rag_search",
        "rag_ingest_file",
        "read_file",
        "search_files",
        "list_directory",
        "recall_memory",
        "save_memory",
        "update_plan",
        "route_to_specialist",
        "submit_structured_findings",
    ],
    "report_automation": [
        "read_file",
        "write_file",
        "list_directory",
        "dispatch_webhook",
        "save_memory",
        "update_plan",
        "route_to_specialist",
        "submit_structured_findings",
    ],
}


@dataclass
class GraphRuntimeState:
    """Complete mutable execution state flowing through StateGraph nodes."""

    run_id: str
    goal: str
    cognitive: WorkflowCognitiveState
    messages: list[LLMMessage] = field(default_factory=list)
    steps_taken: int = 0
    total_tokens: int = 0
    reflection_nudges: int = 0
    last_prose: str = ""
    status: RunStatus = "running"
    pending_approval: PendingApproval | None = None
    trace_path: Path | None = None
    error: str | None = None


class AegisMultiAgentOrchestrator:
    """Coordinates perception, Hybrid RAG, StateGraph multi-agent routing, and HITL."""

    def __init__(
        self,
        config: AegisConfig,
        llm: LLMProvider | None = None,
        approval_callback: ApprovalCallback | None = None,
        on_event: EventCallback | None = None,
    ) -> None:
        self.config = config
        self.llm = llm or create_llm_provider(config)
        self.on_event = on_event

        state_dir = config.state_dir or (config.workspace / ".aegis")
        self.state_dir = state_dir
        self.perceptor = EnvironmentPerceptor(config.workspace)
        self.memory = MemoryStore(state_dir / "memory.db")
        self.checkpoints = RunCheckpointStore(state_dir / "checkpoints.db")

        embedder = create_embedding_provider(config)
        qdrant = (
            QdrantBackend(
                url=config.qdrant_url,
                collection=config.qdrant_collection,
                api_key=config.qdrant_api_key,
            )
            if config.qdrant_url
            else None
        )
        self.rag = HybridRAGPipeline(
            db_path=state_dir / "rag.db",
            embedder=embedder,
            qdrant=qdrant,
        )
        self.policy = AutonomyPolicy(
            workspace_root=config.workspace,
            allow_shell=config.allow_shell,
            allow_web=config.allow_web,
            hitl_approval=config.hitl_approval,
            approval_callback=approval_callback,
        )

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        if self.on_event:
            self.on_event(event_type, payload)

    def _append_trace(self, trace_path: Path | None, event: dict[str, Any]) -> None:
        if not trace_path:
            return
        with trace_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, default=str) + "\n")

    def _build_registry(self, cognitive: WorkflowCognitiveState) -> ToolRegistry:
        registry = ToolRegistry()
        register_filesystem_tools(registry, self.policy)
        if self.config.allow_shell:
            register_shell_tool(registry, self.policy, timeout_s=self.config.shell_timeout_s)
        register_integration_tools(
            registry, self.policy, default_webhook_url=self.config.webhook_url
        )
        register_rag_and_cognitive_tools(
            registry, cognitive, self.perceptor, self.rag, self.memory, self.policy
        )
        return registry

    def _ensure_kb_indexed(self) -> int:
        count = self.rag.count_chunks()
        if count == 0 and self.config.kb_dir and self.config.kb_dir.is_dir():
            stats = self.rag.ingest_directory(self.config.kb_dir)
            count = stats["chunks"]
        return count

    def _build_graph(
        self, registry: ToolRegistry, loop_detector: LoopDetector
    ):
        def perceive_node(state: GraphRuntimeState) -> GraphRuntimeState:
            if state.messages:
                # Resumed from checkpoint; refresh perception delta only
                snap = self.perceptor.perceive()
                if snap.changed_since_last:
                    state.messages.append(
                        LLMMessage(
                            role="user",
                            content="Resumed after checkpoint. Environment delta:\n"
                            + "\n".join(f"- {c}" for c in snap.changed_since_last),
                        )
                    )
                return state

            snap = self.perceptor.perceive()
            kb_chunks = self._ensure_kb_indexed()
            recalled = self.memory.search(state.goal, top_k=4)
            self._emit(
                "perception",
                {
                    "file_count": snap.file_count,
                    "log_files": len(snap.log_files),
                    "kb_chunks": kb_chunks,
                    "recalled_memories": len(recalled),
                },
            )
            state.messages.append(
                LLMMessage(
                    role="user",
                    content=build_initial_goal_prompt(state.goal, snap, recalled, kb_chunks),
                )
            )
            state.cognitive.active_route = "supervisor"
            state.cognitive.route_history.append("supervisor")
            return state

        def make_specialist_node(role: str):
            def run_node(state: GraphRuntimeState) -> GraphRuntimeState:
                if state.steps_taken >= self.config.max_steps:
                    state.status = "failed"
                    state.error = "max_steps_reached"
                    return state

                state.steps_taken += 1
                state.cognitive.active_route = role
                state.cognitive.next_route = None

                self._emit(
                    "step_start",
                    {
                        "step": state.steps_taken,
                        "max_steps": self.config.max_steps,
                        "agent": role,
                    },
                )

                role_sys = build_role_system_prompt(role, str(self.config.workspace))
                turn_messages = [LLMMessage(role="system", content=role_sys), *state.messages]
                schemas = registry.subset(ROLE_TOOL_SETS[role])

                response = self.llm.generate(
                    messages=turn_messages,
                    tools=schemas,
                    temperature=self.config.temperature,
                )
                state.total_tokens += response.usage.total_tokens

                if response.content:
                    state.last_prose = response.content
                    self._emit("thought", {"agent": role, "content": response.content})

                state.messages.append(
                    LLMMessage(
                        role="assistant",
                        content=response.content,
                        tool_calls=response.tool_calls,
                    )
                )
                self._append_trace(
                    state.trace_path,
                    {
                        "type": "agent_turn",
                        "step": state.steps_taken,
                        "agent": role,
                        "content": response.content,
                        "tool_calls": [
                            {"name": tc.name, "arguments": tc.arguments}
                            for tc in response.tool_calls
                        ],
                        "tokens": response.usage.total_tokens,
                    },
                )

                if not response.tool_calls:
                    if state.reflection_nudges < 1 and state.steps_taken < self.config.max_steps:
                        state.reflection_nudges += 1
                        nudge = (
                            "Reflection check: Invoke a tool to continue work, route via "
                            "`route_to_specialist`, or finalize via `submit_structured_findings`."
                        )
                        state.messages.append(LLMMessage(role="user", content=nudge))
                        self._emit("reflection", {"agent": role, "message": nudge})
                        return state

                    state.cognitive.findings = StructuredFindings(
                        severity="info",
                        category="secops",
                        summary=state.last_prose or "Workflow concluded.",
                        verification_evidence="Concluded by LLM response.",
                    )
                    state.cognitive.completed = True
                    state.status = "completed"
                    return state

                mutated = False
                loop_hit = False

                for idx, tc in enumerate(response.tool_calls):
                    self._emit(
                        "tool_call",
                        {"agent": role, "name": tc.name, "arguments": tc.arguments},
                    )
                    if loop_detector.record_and_check(tc.name, tc.arguments):
                        loop_hit = True

                    res = registry.execute(tc)
                    if res.requires_approval:
                        # Pause graph execution at HITL checkpoint
                        state.status = "awaiting_approval"
                        state.pending_approval = PendingApproval(
                            action_type="hitl_gate",
                            description=res.error or "Operator approval required.",
                            tool_call=tc,
                            requested_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        )
                        # Record placeholder responses for any remaining unexecuted calls
                        state.messages.append(
                            LLMMessage(
                                role="tool",
                                name=tc.name,
                                tool_call_id=tc.id,
                                content="PAUSED: Awaiting Human-in-the-Loop operator approval.",
                            )
                        )
                        for rem in response.tool_calls[idx + 1 :]:
                            state.messages.append(
                                LLMMessage(
                                    role="tool",
                                    name=rem.name,
                                    tool_call_id=rem.id,
                                    content="SKIPPED: Workflow paused pending prior approval.",
                                )
                            )
                        self._emit(
                            "hitl_paused",
                            {"run_id": state.run_id, "description": state.pending_approval.description},
                        )
                        return state

                    if tc.name in MUTATING_TOOLS and res.success:
                        mutated = True

                    self._emit(
                        "tool_result",
                        {
                            "agent": role,
                            "name": tc.name,
                            "success": res.success,
                            "preview": res.to_model_text()[:260],
                        },
                    )
                    self._append_trace(
                        state.trace_path,
                        {
                            "type": "tool_result",
                            "step": state.steps_taken,
                            "agent": role,
                            "name": tc.name,
                            "success": res.success,
                            "output": res.to_model_text()[:4000],
                        },
                    )
                    state.messages.append(
                        LLMMessage(
                            role="tool",
                            name=tc.name,
                            tool_call_id=tc.id,
                            content=res.to_model_text(),
                        )
                    )

                if state.cognitive.completed:
                    state.status = "completed"
                    return state

                if mutated:
                    delta = self.perceptor.perceive()
                    if delta.changed_since_last:
                        state.messages.append(
                            LLMMessage(
                                role="user",
                                content="Environment delta observed:\n"
                                + "\n".join(f"- {c}" for c in delta.changed_since_last),
                            )
                        )
                        self._emit(
                            "perception_delta", {"changes": delta.changed_since_last}
                        )

                if loop_hit:
                    warn = (
                        "Self-Correction Alert: Identical tool call repeated multiple times. "
                        "Reflect, revise your plan, or route to another specialist."
                    )
                    state.messages.append(LLMMessage(role="user", content=warn))
                    self._emit("reflection", {"agent": role, "message": warn})

                return state

            return run_node

        def route_after_agent(state: GraphRuntimeState) -> str:
            if state.status in {"awaiting_approval", "completed", "failed"}:
                return END
            if state.cognitive.completed:
                state.status = "completed"
                return END
            if state.steps_taken >= self.config.max_steps:
                state.status = "failed"
                state.error = "max_steps_reached"
                return END
            target = state.cognitive.next_route or state.cognitive.active_route
            if not state.cognitive.route_history or state.cognitive.route_history[-1] != target:
                state.cognitive.route_history.append(target)
                self._emit("route", {"to": target})
            return target

        graph = StateGraph[GraphRuntimeState]()
        graph.add_node("perceive", perceive_node)
        for role_name in ("supervisor", "soc_analyst", "grc_rag", "report_automation"):
            graph.add_node(role_name, make_specialist_node(role_name))
            graph.add_conditional_edges(role_name, route_after_agent)

        graph.set_entry_point("perceive")
        graph.add_conditional_edges(
            "perceive", lambda s: s.cognitive.active_route or "supervisor"
        )
        return graph.compile()

    def _save_checkpoint(self, state: GraphRuntimeState) -> None:
        payload = {
            "run_id": state.run_id,
            "goal": state.goal,
            "status": state.status,
            "steps_taken": state.steps_taken,
            "total_tokens": state.total_tokens,
            "active_route": state.cognitive.active_route,
            "route_history": state.cognitive.route_history,
            "plan": [p.to_dict() for p in state.cognitive.plan],
            "findings": state.cognitive.findings.to_dict(),
            "trace_path": str(state.trace_path) if state.trace_path else None,
            "error": state.error,
            "messages": [
                {
                    "role": m.role,
                    "content": m.content,
                    "name": m.name,
                    "tool_call_id": m.tool_call_id,
                    "tool_calls": [
                        {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                        for tc in m.tool_calls
                    ],
                }
                for m in state.messages
            ],
            "pending_approval": (
                {
                    "action_type": state.pending_approval.action_type,
                    "description": state.pending_approval.description,
                    "requested_at": state.pending_approval.requested_at,
                    "tool_call": {
                        "id": state.pending_approval.tool_call.id,
                        "name": state.pending_approval.tool_call.name,
                        "arguments": state.pending_approval.tool_call.arguments,
                    },
                }
                if state.pending_approval
                else None
            ),
        }
        self.checkpoints.save(state.run_id, state.status, state.goal, payload)

    def _to_result(self, state: GraphRuntimeState) -> WorkflowRunResult:
        return WorkflowRunResult(
            run_id=state.run_id,
            goal=state.goal,
            status=state.status,
            active_route=state.cognitive.active_route,
            steps_taken=state.steps_taken,
            total_tokens=state.total_tokens,
            findings=state.cognitive.findings,
            plan=state.cognitive.plan,
            route_history=state.cognitive.route_history,
            pending_approval=state.pending_approval,
            trace_path=str(state.trace_path) if state.trace_path else None,
            error=state.error,
        )

    def run(self, goal: str, run_id: str | None = None) -> WorkflowRunResult:
        clean_goal = goal.strip()
        if not clean_goal:
            raise ValueError("Goal must be non-empty.")

        rid = run_id or uuid.uuid4().hex[:12]
        traces_dir = self.state_dir / "traces"
        traces_dir.mkdir(parents=True, exist_ok=True)
        trace_path = traces_dir / f"run_{rid}.jsonl"

        cognitive = WorkflowCognitiveState(goal=clean_goal)
        state = GraphRuntimeState(
            run_id=rid,
            goal=clean_goal,
            cognitive=cognitive,
            trace_path=trace_path,
        )
        return self._execute_state(state)

    def resume(self, run_id: str, approved: bool) -> WorkflowRunResult:
        saved = self.checkpoints.load(run_id)
        if not saved:
            raise KeyError(f"No checkpointed workflow found for run_id='{run_id}'.")
        if saved.get("status") != "awaiting_approval":
            raise ValueError(f"Run '{run_id}' is not awaiting approval (status={saved.get('status')}).")

        cognitive = WorkflowCognitiveState(
            goal=saved["goal"],
            active_route=saved.get("active_route", "supervisor"),
            route_history=list(saved.get("route_history") or ["supervisor"]),
            plan=[
                PlanStep(
                    id=s["id"],
                    title=s["title"],
                    owner=s.get("owner", "supervisor"),
                    status=s.get("status", "pending"),
                    notes=s.get("notes", ""),
                )
                for s in (saved.get("plan") or [])
            ],
        )
        messages = [
            LLMMessage(
                role=m["role"],
                content=m.get("content", ""),
                name=m.get("name"),
                tool_call_id=m.get("tool_call_id"),
                tool_calls=[
                    ToolCall(id=tc["id"], name=tc["name"], arguments=tc.get("arguments") or {})
                    for tc in (m.get("tool_calls") or [])
                ],
            )
            for m in (saved.get("messages") or [])
        ]

        pending = saved.get("pending_approval") or {}
        pending_tc_raw = pending.get("tool_call") or {}
        pending_tc = ToolCall(
            id=pending_tc_raw.get("id", "resumed"),
            name=pending_tc_raw.get("name", ""),
            arguments=pending_tc_raw.get("arguments") or {},
        )

        registry = self._build_registry(cognitive)
        if approved and pending_tc.name:
            if pending_tc.name == "run_command":
                self.policy.grant_once(f"cmd:{str(pending_tc.arguments.get('command', '')).strip()}")
            elif pending_tc.name == "dispatch_webhook":
                url = str(pending_tc.arguments.get("url") or self.config.webhook_url).strip()
                self.policy.grant_once(f"webhook:{url}")
            exec_res = registry.execute(pending_tc)
            messages.append(
                LLMMessage(
                    role="user",
                    content=f"Operator APPROVED `{pending_tc.name}`. Execution result:\n{exec_res.to_model_text()}",
                )
            )
        else:
            messages.append(
                LLMMessage(
                    role="user",
                    content=f"Operator DENIED `{pending_tc.name}`. Choose a safe alternative or report the limitation.",
                )
            )

        state = GraphRuntimeState(
            run_id=run_id,
            goal=saved["goal"],
            cognitive=cognitive,
            messages=messages,
            steps_taken=int(saved.get("steps_taken", 0)),
            total_tokens=int(saved.get("total_tokens", 0)),
            status="running",
            pending_approval=None,
            trace_path=Path(saved["trace_path"]) if saved.get("trace_path") else None,
        )
        return self._execute_state(state, registry=registry)

    def _execute_state(
        self, state: GraphRuntimeState, registry: ToolRegistry | None = None
    ) -> WorkflowRunResult:
        reg = registry or self._build_registry(state.cognitive)
        compiled = self._build_graph(reg, LoopDetector())
        final_state = compiled.invoke(state, max_hops=max(self.config.max_steps * 2, 30))

        if final_state.status == "running":
            final_state.status = "failed"
            final_state.error = "max_steps_reached"

        self._save_checkpoint(final_state)

        if final_state.status in {"completed", "failed"}:
            self.memory.add(
                kind="episode",
                goal=final_state.goal,
                summary=(final_state.cognitive.findings.summary or final_state.last_prose or "Run finished.")[:1000],
                outcome=final_state.status,
                tags=[
                    final_state.cognitive.findings.severity,
                    final_state.cognitive.findings.category,
                    final_state.status,
                ],
            )
        return self._to_result(final_state)

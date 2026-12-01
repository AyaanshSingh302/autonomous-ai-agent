"""Hybrid RAG, episodic memory, planning, routing, and structured output tools."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from aegis_secops.engine.policy import AutonomyPolicy
from aegis_secops.llm.base import ToolSchema
from aegis_secops.memory.store import MemoryStore
from aegis_secops.models import PlanStep, StructuredFindings
from aegis_secops.perception.perceptor import EnvironmentPerceptor
from aegis_secops.rag.pipeline import HybridRAGPipeline
from aegis_secops.tools.registry import ToolDefinition, ToolRegistry


@dataclass
class WorkflowCognitiveState:
    """Shared StateGraph cognitive state mutated by LLM routing and meta-tools."""

    goal: str
    active_route: str = "supervisor"
    next_route: str | None = None
    route_history: list[str] = field(default_factory=list)
    plan: list[PlanStep] = field(default_factory=list)
    findings: StructuredFindings = field(default_factory=StructuredFindings)
    completed: bool = False


def register_rag_and_cognitive_tools(
    registry: ToolRegistry,
    state: WorkflowCognitiveState,
    perceptor: EnvironmentPerceptor,
    rag: HybridRAGPipeline,
    memory: MemoryStore,
    policy: AutonomyPolicy,
) -> None:
    def rag_search(args: dict[str, Any]) -> str:
        query = str(args.get("query", "")).strip()
        if not query:
            raise ValueError("query must be non-empty.")
        top_k = max(1, min(10, int(args.get("top_k") or 4)))
        chunks = rag.search(query, top_k=top_k)
        if not chunks:
            return "No matching documents in knowledge base."
        blocks: list[str] = []
        for idx, c in enumerate(chunks, start=1):
            blocks.append(
                f"[{idx}] Source: {c.source} | Title: {c.title} | "
                f"RRF={c.rrf_score} (dense={c.dense_score}, bm25={c.bm25_score})\n{c.content}"
            )
        return "\n\n---\n\n".join(blocks)

    def rag_ingest_file(args: dict[str, Any]) -> str:
        path = policy.resolve_workspace_path(str(args.get("path", "")))
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {args.get('path')}")
        text = path.read_text(encoding="utf-8", errors="replace")
        rel = path.relative_to(policy.workspace_root).as_posix()
        added = rag.ingest_text(source=rel, title=path.stem, text=text)
        return f"Ingested {added} chunks from {rel} into Hybrid RAG."

    def update_plan(args: dict[str, Any]) -> str:
        raw_steps = args.get("steps") or []
        if not isinstance(raw_steps, list) or not raw_steps:
            raise ValueError("steps must be a non-empty list.")
        valid = {"pending", "in_progress", "completed", "blocked", "failed"}
        parsed: list[PlanStep] = []
        for idx, item in enumerate(raw_steps, start=1):
            if not isinstance(item, dict):
                continue
            status = str(item.get("status", "pending"))
            parsed.append(
                PlanStep(
                    id=str(item.get("id") or f"step-{idx}"),
                    title=str(item.get("title") or f"Step {idx}"),
                    owner=str(item.get("owner") or "supervisor"),
                    status=status if status in valid else "pending",  # type: ignore[arg-type]
                    notes=str(item.get("notes") or ""),
                )
            )
        state.plan = parsed
        return "Plan updated:\n" + "\n".join(
            f"- [{s.status}] ({s.owner}) {s.id}: {s.title}" for s in state.plan
        )

    def route_to_specialist(args: dict[str, Any]) -> str:
        target = str(args.get("specialist", "")).strip()
        reason = str(args.get("reason", "")).strip()
        allowed = {"supervisor", "soc_analyst", "grc_rag", "report_automation"}
        if target not in allowed:
            raise ValueError(f"Unknown specialist '{target}'. Choose from: {', '.join(sorted(allowed))}")
        state.next_route = target
        return f"Routing workflow to '{target}'. Reason: {reason}"

    def perceive_environment(_args: dict[str, Any]) -> str:
        return perceptor.perceive().to_prompt_context()

    def recall_memory(args: dict[str, Any]) -> str:
        query = str(args.get("query", "")).strip() or state.goal
        top_k = max(1, min(10, int(args.get("top_k") or 5)))
        hits = memory.search(query, top_k=top_k)
        if not hits:
            return "No relevant episodic memories found."
        return "\n".join(
            f"[{m.kind} sim={m.similarity:.2f} {m.created_at}] {m.goal} -> {m.summary}"
            for m in hits
        )

    def save_memory(args: dict[str, Any]) -> str:
        summary = str(args.get("summary", "")).strip()
        if not summary:
            raise ValueError("summary must be non-empty.")
        kind = str(args.get("kind", "fact")).strip().lower()
        if kind not in {"fact", "reflection", "episode"}:
            kind = "fact"
        entry = memory.add(
            kind=kind,
            goal=state.goal,
            summary=summary,
            outcome=str(args.get("outcome", "")),
            tags=[str(t) for t in (args.get("tags") or [])],
        )
        return f"Saved memory #{entry.id} ({entry.kind})."

    def submit_structured_findings(args: dict[str, Any]) -> str:
        severity = str(args.get("severity", "info")).lower()
        if severity not in {"critical", "high", "medium", "low", "info"}:
            severity = "info"
        summary = str(args.get("summary", "")).strip()
        evidence = str(args.get("verification_evidence", "")).strip()
        if not summary:
            raise ValueError("summary is required.")
        state.findings = StructuredFindings(
            severity=severity,  # type: ignore[arg-type]
            category=str(args.get("category", "secops")),
            summary=summary,
            affected_assets=[str(x) for x in (args.get("affected_assets") or [])],
            indicators=[str(x) for x in (args.get("indicators") or [])],
            compliance_mappings=[str(x) for x in (args.get("compliance_mappings") or [])],
            recommended_actions=[str(x) for x in (args.get("recommended_actions") or [])],
            verification_evidence=evidence,
            report_path=str(args.get("report_path") or "") or None,
        )
        state.completed = True
        return "Structured findings submitted and workflow marked completed."

    registry.register(
        ToolDefinition(
            schema=ToolSchema(
                name="rag_search",
                description="Hybrid RAG search (Dense Vectors + BM25 + RRF) over security, DPDP, ISO 27001, and Zero Trust knowledge bases.",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "top_k": {"type": "integer"},
                    },
                    "required": ["query"],
                },
            ),
            handler=rag_search,
        )
    )
    registry.register(
        ToolDefinition(
            schema=ToolSchema(
                name="rag_ingest_file",
                description="Chunk, embed, and index a workspace document into the Hybrid RAG store.",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            ),
            handler=rag_ingest_file,
        )
    )
    registry.register(
        ToolDefinition(
            schema=ToolSchema(
                name="update_plan",
                description="Create or update the multi-agent execution plan and step statuses.",
                parameters={
                    "type": "object",
                    "properties": {
                        "steps": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": {"type": "string"},
                                    "title": {"type": "string"},
                                    "owner": {"type": "string"},
                                    "status": {
                                        "type": "string",
                                        "enum": ["pending", "in_progress", "completed", "blocked", "failed"],
                                    },
                                    "notes": {"type": "string"},
                                },
                                "required": ["id", "title", "status"],
                            },
                        }
                    },
                    "required": ["steps"],
                },
            ),
            handler=update_plan,
        )
    )
    registry.register(
        ToolDefinition(
            schema=ToolSchema(
                name="route_to_specialist",
                description="Route control in the StateGraph to a specialist agent (`soc_analyst`, `grc_rag`, `report_automation`, or `supervisor`).",
                parameters={
                    "type": "object",
                    "properties": {
                        "specialist": {
                            "type": "string",
                            "enum": ["supervisor", "soc_analyst", "grc_rag", "report_automation"],
                        },
                        "reason": {"type": "string"},
                    },
                    "required": ["specialist", "reason"],
                },
            ),
            handler=route_to_specialist,
        )
    )
    registry.register(
        ToolDefinition(
            schema=ToolSchema(
                name="perceive_environment",
                description="Re-scan workspace files, security logs, git status, and file change deltas.",
                parameters={"type": "object", "properties": {}, "required": []},
            ),
            handler=perceive_environment,
        )
    )
    registry.register(
        ToolDefinition(
            schema=ToolSchema(
                name="recall_memory",
                description="Retrieve semantically similar prior incidents or lessons from persistent memory.",
                parameters={
                    "type": "object",
                    "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}},
                    "required": ["query"],
                },
            ),
            handler=recall_memory,
        )
    )
    registry.register(
        ToolDefinition(
            schema=ToolSchema(
                name="save_memory",
                description="Persist a reusable security finding, compliance mapping, or reflection to memory.",
                parameters={
                    "type": "object",
                    "properties": {
                        "kind": {"type": "string", "enum": ["fact", "reflection", "episode"]},
                        "summary": {"type": "string"},
                        "outcome": {"type": "string"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["summary"],
                },
            ),
            handler=save_memory,
        )
    )
    registry.register(
        ToolDefinition(
            schema=ToolSchema(
                name="submit_structured_findings",
                description="Submit final schema-validated SecOps/GRC findings and mark the workflow complete.",
                parameters={
                    "type": "object",
                    "properties": {
                        "severity": {"type": "string", "enum": ["critical", "high", "medium", "low", "info"]},
                        "category": {"type": "string"},
                        "summary": {"type": "string"},
                        "affected_assets": {"type": "array", "items": {"type": "string"}},
                        "indicators": {"type": "array", "items": {"type": "string"}},
                        "compliance_mappings": {"type": "array", "items": {"type": "string"}},
                        "recommended_actions": {"type": "array", "items": {"type": "string"}},
                        "verification_evidence": {"type": "string"},
                        "report_path": {"type": "string"},
                    },
                    "required": ["severity", "category", "summary", "verification_evidence"],
                },
            ),
            handler=submit_structured_findings,
        )
    )

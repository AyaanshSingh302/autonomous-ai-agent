"""Core domain models for Aegis SecOps & GRC multi-agent workflows."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

PlanStepStatus = Literal["pending", "in_progress", "completed", "blocked", "failed"]
MessageRole = Literal["system", "user", "assistant", "tool"]
RunStatus = Literal["running", "awaiting_approval", "completed", "failed"]
SpecialistRole = Literal["supervisor", "soc_analyst", "grc_rag", "report_automation"]


@dataclass
class PlanStep:
    """Sub-goal tracked dynamically inside the agent workflow."""

    id: str
    title: str
    owner: str = "supervisor"
    status: PlanStepStatus = "pending"
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "owner": self.owner,
            "status": self.status,
            "notes": self.notes,
        }


@dataclass
class ToolCall:
    """Normalized LLM tool invocation."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolResult:
    """Result returned to the reasoning loop after executing a tool."""

    tool_call_id: str
    name: str
    success: bool
    output: str
    error: str | None = None
    requires_approval: bool = False

    def to_model_text(self) -> str:
        if self.success:
            return self.output
        return f"ERROR: {self.error or self.output or 'Tool execution failed.'}"


@dataclass
class TokenUsage:
    """Token counts reported by the LLM backend."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass
class LLMMessage:
    """Provider-agnostic chat message."""

    role: MessageRole
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


@dataclass
class LLMResponse:
    """Normalized LLM response."""

    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)
    stop_reason: str = ""


@dataclass
class PerceptionSnapshot:
    """Live snapshot of the workspace, logs, system tools, and file deltas."""

    timestamp: str
    workspace_root: str
    os_info: str
    python_version: str
    available_binaries: list[str] = field(default_factory=list)
    git_branch: str | None = None
    git_status: str | None = None
    file_count: int = 0
    files_preview: list[str] = field(default_factory=list)
    log_files: list[str] = field(default_factory=list)
    file_hashes: dict[str, str] = field(default_factory=dict)
    changed_since_last: list[str] = field(default_factory=list)

    def to_prompt_context(self) -> str:
        lines = [
            f"Timestamp: {self.timestamp}",
            f"Workspace: {self.workspace_root}",
            f"Runtime: {self.os_info} | Python {self.python_version}",
            f"Available CLI tools: {', '.join(self.available_binaries) or 'none'}",
            f"Git branch: {self.git_branch or 'not a git repository'}",
        ]
        if self.git_status:
            lines.append(f"Git status:\n{self.git_status}")
        if self.log_files:
            lines.append(f"Detected log/alert files: {', '.join(self.log_files)}")
        lines.append(f"Workspace files ({self.file_count} indexed):")
        if self.files_preview:
            lines.extend(f"  - {rel}" for rel in self.files_preview)
        else:
            lines.append("  (empty workspace)")
        if self.changed_since_last:
            lines.append("Observed changes since previous perception cycle:")
            lines.extend(f"  * {c}" for c in self.changed_since_last)
        return "\n".join(lines)


@dataclass
class RAGChunk:
    """Retrieved document chunk from Hybrid RAG (dense + BM25 + RRF)."""

    chunk_id: str
    source: str
    title: str
    content: str
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class MemoryEntry:
    """Persistent episodic or semantic memory entry."""

    id: int | None
    created_at: str
    kind: Literal["episode", "fact", "reflection"]
    goal: str
    summary: str
    outcome: str = ""
    tags: list[str] = field(default_factory=list)
    similarity: float = 0.0


@dataclass
class StructuredFindings:
    """Schema-validated structured output produced by the multi-agent workflow."""

    severity: Literal["critical", "high", "medium", "low", "info"] = "info"
    category: str = "general"
    summary: str = ""
    affected_assets: list[str] = field(default_factory=list)
    indicators: list[str] = field(default_factory=list)
    compliance_mappings: list[str] = field(default_factory=list)
    recommended_actions: list[str] = field(default_factory=list)
    verification_evidence: str = ""
    report_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "category": self.category,
            "summary": self.summary,
            "affected_assets": self.affected_assets,
            "indicators": self.indicators,
            "compliance_mappings": self.compliance_mappings,
            "recommended_actions": self.recommended_actions,
            "verification_evidence": self.verification_evidence,
            "report_path": self.report_path,
        }


@dataclass
class PendingApproval:
    """Represents a Human-in-the-Loop checkpoint awaiting operator decision."""

    action_type: str
    description: str
    tool_call: ToolCall
    requested_at: str


@dataclass
class WorkflowRunResult:
    """Complete outcome of a multi-agent StateGraph execution."""

    run_id: str
    goal: str
    status: RunStatus
    active_route: str
    steps_taken: int
    total_tokens: int
    findings: StructuredFindings = field(default_factory=StructuredFindings)
    plan: list[PlanStep] = field(default_factory=list)
    route_history: list[str] = field(default_factory=list)
    pending_approval: PendingApproval | None = None
    trace_path: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "goal": self.goal,
            "status": self.status,
            "active_route": self.active_route,
            "steps_taken": self.steps_taken,
            "total_tokens": self.total_tokens,
            "findings": self.findings.to_dict(),
            "plan": [p.to_dict() for p in self.plan],
            "route_history": self.route_history,
            "pending_approval": (
                {
                    "action_type": self.pending_approval.action_type,
                    "description": self.pending_approval.description,
                    "requested_at": self.pending_approval.requested_at,
                }
                if self.pending_approval
                else None
            ),
            "trace_path": self.trace_path,
            "error": self.error,
        }

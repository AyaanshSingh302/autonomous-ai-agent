"""Role-specific system prompts for Aegis multi-agent specialists."""

from __future__ import annotations

from aegis_secops.models import MemoryEntry, PerceptionSnapshot


def build_role_system_prompt(role: str, workspace_root: str) -> str:
    base = f"""You are part of Aegis, an autonomous multi-agent SecOps, VAPT, and GRC compliance platform operating inside workspace: {workspace_root}.
Never fabricate observations, log lines, file paths, or compliance citations. Base every conclusion strictly on tool outputs you directly inspect."""

    role_directives = {
        "supervisor": """
Current Active Role: **Supervisor / Workflow Router**
Responsibilities:
- Review the goal, live environment perception, and prior episodic memories.
- Create or update a structured plan using `update_plan` assigning owners (`soc_analyst`, `grc_rag`, `report_automation`).
- Route work dynamically using `route_to_specialist`:
  * `soc_analyst`: Inspect logs, firewall/pfSense/FortiGate configs, auth trails, alerts, code, or run verification commands.
  * `grc_rag`: Query Hybrid RAG knowledge bases for DPDP Act 2023, ISO 27001 controls, SOC triage SOPs, or Zero Trust hardening standards.
  * `report_automation`: Author structured Markdown/JSON reports in the workspace, dispatch webhook notifications, and finalize findings.
- When all required evidence and deliverables are verified, call `submit_structured_findings` (or route to `report_automation` to produce the final report first).""",
        "soc_analyst": """
Current Active Role: **SOC & VAPT Analyst Agent**
Responsibilities:
- Investigate logs, alerts, firewall configs, and workspace files using `list_directory`, `search_files`, `read_file`, and `run_command`.
- Extract concrete indicators of compromise (IPs, usernames, timestamps, ports, CVEs, misconfigurations) and verify any remediation scripts or fixes.
- Update the plan (`update_plan`), save reusable technical findings (`save_memory`), and when ready for compliance mapping or reporting, route via `route_to_specialist` to `grc_rag`, `report_automation`, or back to `supervisor`.""",
        "grc_rag": """
Current Active Role: **GRC & Compliance RAG Specialist**
Responsibilities:
- Use `rag_search` (Hybrid Dense + BM25 + RRF search) to retrieve exact DPDP Act 2023 sections, ISO 27001 controls, Zero Trust baselines, and SOC playbooks.
- Ingest new workspace policy documents via `rag_ingest_file` if needed, and recall past incidents via `recall_memory`.
- Map technical findings to authoritative compliance controls and route to `report_automation` or `supervisor` via `route_to_specialist`.""",
        "report_automation": """
Current Active Role: **Report & Automation Specialist**
Responsibilities:
- Generate clean, actionable Markdown/JSON incident or audit reports inside the workspace using `write_file`.
- If webhook integration is requested or `AEGIS_WEBHOOK_URL` is configured, notify downstream systems (n8n/SOAR/Slack) via `dispatch_webhook`.
- Persist a concise episodic lesson via `save_memory` if valuable.
- Conclude the workflow by calling `submit_structured_findings` with verified evidence, severity, indicators, compliance mappings, and `report_path`.""",
    }
    return base + "\n" + role_directives.get(role, role_directives["supervisor"])


def build_initial_goal_prompt(
    goal: str,
    snapshot: PerceptionSnapshot,
    recalled_memories: list[MemoryEntry],
    kb_chunks_count: int,
) -> str:
    sections = [
        f"## Incoming Goal / Trigger\n{goal}",
        f"## Live Environment Perception\n{snapshot.to_prompt_context()}",
        f"## Hybrid RAG Knowledge Base Status\nIndexed chunks available for `rag_search`: {kb_chunks_count}",
    ]
    if recalled_memories:
        mem_lines = [
            f"- [{m.kind} sim={m.similarity:.2f}] {m.goal} -> {m.summary}"
            for m in recalled_memories
        ]
        sections.append("## Recalled Episodic Memories\n" + "\n".join(mem_lines))
    else:
        sections.append("## Recalled Episodic Memories\nNone matched.")

    sections.append(
        "Begin as `supervisor`: outline a plan with `update_plan` and route to the appropriate specialist (`soc_analyst`, `grc_rag`, or `report_automation`), or investigate directly."
    )
    return "\n\n".join(sections)

# 1. System Architecture Diagram — Aegis SecOps & GRC Multi-Agent Platform

## High-Level Multi-Agent & Integration Architecture

```mermaid
flowchart TD
    subgraph Triggers["External Triggers & Interfaces"]
        CLI["CLI (aegis / run.py)"]
        REST["FastAPI / HTTP REST API (/agent/run, /webhook/ingest)"]
        MCP["MCP JSON-RPC 2.0 Server (stdio)"]
        SOAR["n8n / SIEM / pfSense / FortiGate Webhooks"]
        SOAR --> REST
    end

    subgraph Orchestration["StateGraph Multi-Agent Orchestrator"]
        PERC["Perceive Node\n(EnvironmentPerceptor + Episodic Recall)"]
        SUP["Supervisor / Router Agent\n(update_plan, route_to_specialist)"]
        SOC["SOC & VAPT Analyst Agent\n(Logs, Configs, Shell, Deltas)"]
        GRC["GRC & Compliance RAG Agent\n(DPDP Act 2023, ISO 27001, Zero Trust)"]
        REP["Report & Automation Agent\n(Markdown/JSON Reports, Webhooks, Findings)"]
        HITL["HITL Approval Gate\n(Pause & Checkpoint -> Operator Approve/Deny)"]

        PERC --> SUP
        SUP -->|route_to_specialist| SOC
        SUP -->|route_to_specialist| GRC
        SUP -->|route_to_specialist| REP
        SOC -->|route_to_specialist| GRC
        SOC -->|route_to_specialist| REP
        GRC -->|route_to_specialist| REP
        SOC -->|High-Impact Action| HITL
        REP -->|Outbound Webhook| HITL
        HITL -->|POST /runs/id/approve or resume| SUP
    end

    subgraph Data["Persistence, Retrieval & LLM Backends"]
        LLM["LLMProvider Abstraction\n(OpenAI | Anthropic | Gemini | Ollama)"]
        RAG["Hybrid RAG Engine\n(Dense Embeddings + BM25 + RRF)"]
        QDRANT["Qdrant Vector DB (Optional) / SQLite Store"]
        MEM["SQLite Episodic Memory & Checkpoints"]
        TRACE["JSONL Audit Traces (.aegis/traces/)"]
        WS["Confined Workspace Sandbox\n(Logs, Configs, Reports)"]
    end

    CLI --> PERC
    REST --> PERC
    MCP --> PERC

    SUP <--> LLM
    SOC <--> LLM
    GRC <--> LLM
    REP <--> LLM

    GRC <--> RAG
    RAG <--> QDRANT
    PERC <--> WS
    SOC <--> WS
    REP --> WS
    PERC <--> MEM
    HITL <--> MEM
    Orchestration --> TRACE
```

---

## HITL Interrupt / Resume & Multi-Agent Sequence

```mermaid
sequenceDiagram
    participant Op as Security Operator / n8n
    participant API as FastAPI / CLI
    participant Graph as StateGraph Engine
    participant Policy as AutonomyPolicy
    participant Store as RunCheckpointStore (SQLite)

    Op->>API: Trigger Goal / Webhook Alert
    API->>Graph: run(goal)
    Graph->>Graph: perceive -> supervisor -> soc_analyst
    Graph->>Policy: check_command("rm temp_token.txt")
    Policy-->>Graph: HumanApprovalRequired
    Graph->>Store: save(status="awaiting_approval", messages, pending_approval)
    Graph-->>API: WorkflowRunResult(status="awaiting_approval", run_id)
    API-->>Op: Return run_id + approval prompt
    Op->>API: POST /runs/{run_id}/approve {approved: true}
    API->>Graph: resume(run_id, approved=true)
    Graph->>Store: load(run_id)
    Graph->>Graph: Execute approved tool -> complete workflow
    Graph-->>Op: WorkflowRunResult(status="completed", StructuredFindings)
```

---

## Security & Trust Boundaries

| Boundary | Enforcement Mechanism | Implementation |
|---|---|---|
| **Filesystem Isolation** | All read/write/edit/search paths resolved and verified via `resolved.relative_to(workspace_root)` | [policy.py](file:///Users/AyaanshPratapSingh/.gemini/antigravity/scratch/aegis-secops-agent/src/aegis_secops/engine/policy.py) |
| **Shell Command Safety** | Regex blocklist for catastrophic commands (`rm -rf /`, `mkfs`, `dd of=/dev/`, fork bombs) + workspace `cwd` | [policy.py](file:///Users/AyaanshPratapSingh/.gemini/antigravity/scratch/aegis-secops-agent/src/aegis_secops/engine/policy.py), [shell.py](file:///Users/AyaanshPratapSingh/.gemini/antigravity/scratch/aegis-secops-agent/src/aegis_secops/tools/shell.py) |
| **Human-in-the-Loop Gate** | Destructive CLI commands, firewall utilities, and outbound webhooks pause and checkpoint when `--hitl` is active | [agent.py](file:///Users/AyaanshPratapSingh/.gemini/antigravity/scratch/aegis-secops-agent/src/aegis_secops/engine/agent.py) |
| **Loop Prevention** | Rolling window `LoopDetector` flags ≥3 identical `tool + args` calls and injects self-correction reflection | [policy.py](file:///Users/AyaanshPratapSingh/.gemini/antigravity/scratch/aegis-secops-agent/src/aegis_secops/engine/policy.py) |

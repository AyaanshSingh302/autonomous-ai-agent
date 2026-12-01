# Aegis SecOps & GRC Autonomous Multi-Agent Platform

**Aegis** is an autonomous, multi-agent AI engineering system designed for **Security Operations (24x7 SOC), VAPT, GRC Compliance (DPDP Act 2023 & ISO 27001), and Zero Trust Infrastructure (pfSense / FortiGate)** automation.

It uses a LangGraph-inspired **StateGraph** orchestrator with dynamic LLM-driven agent routing, **Hybrid RAG (Dense Vector Search + BM25 + Reciprocal Rank Fusion)**, **persistent episodic memory**, **Human-in-the-Loop (HITL)** checkpoint/resume workflows, a **Model Context Protocol (MCP)** stdio server, and a **FastAPI REST & Webhook service** ready for n8n, SIEM, or Docker deployment.

> **100% Autonomous LLM Reasoning:** Aegis contains **no hardcoded responses, static outputs, or rule-based decision trees**. Every plan, specialist handoff, log investigation, RAG query, and structured security report is decided dynamically at runtime by the configured LLM.

---

## Architecture & Alignment with Modern Agentic AI Stack

```text
  Webhook / SIEM / n8n / CLI Trigger
                 |
                 v
   +-------------+--------------+
   |     Perceive Node          |  <-- Scans workspace, pfSense/FortiGate logs,
   | (EnvironmentPerceptor)     |      file deltas, git state, & episodic memory
   +-------------+--------------+
                 |
                 v
   +-------------+--------------+
   |   Supervisor / Router      |  <-- Dynamic LLM routing via StateGraph
   +--+----------+-----------+--+      conditional edges (`route_to_specialist`)
      |          |           |
      v          v           v
+----------+ +--------+ +--------------------+
|SOC/VAPT  | |GRC RAG | |Report & Automation |
|Analyst   | |Agent   | |Agent               |
+----+-----+ +---+----+ +---------+----------+
     |           |                |
     v           v                v
 [Logs/FS/   [Hybrid RAG:     [Markdown/JSON Reports +
  Shell]     Dense + BM25      Outbound Webhooks +
             + Qdrant/SQLite]  Structured Findings]
                 |
                 v
   +-------------+--------------+
   | HITL Approval & Checkpoint |  <-- Pauses & persists state for operator
   |   (Interrupt / Resume)     |      approval on high-impact actions
   +----------------------------+
```

### Core Capabilities

1. **Multi-Agent StateGraph Orchestration (`src/aegis_secops/orchestration/graph.py`, `src/aegis_secops/engine/agent.py`)**
   - `supervisor`: Decomposes incoming alerts/goals (`update_plan`) and routes dynamically across specialists (`route_to_specialist`).
   - `soc_analyst`: Inspects firewall/auth logs (`pfSense`, `FortiGate`, `syslog`), configs, and workspace files; executes verification commands in a workspace-confined sandbox.
   - `grc_rag`: Queries Hybrid RAG knowledge bases for **DPDP Act 2023**, **ISO/IEC 27001:2022 Annex A**, and **Zero Trust hardening baselines**.
   - `report_automation`: Generates workspace Markdown/JSON reports, dispatches outbound JSON webhooks (n8n/Slack/SOAR), and emits schema-validated `StructuredFindings`.
2. **Hybrid RAG Pipeline (`src/aegis_secops/rag/pipeline.py`)**
   - Chunking with overlap + **Dense Vector Embeddings** (OpenAI `text-embedding-3-small`, Gemini `text-embedding-004`, or built-in deterministic feature-hashed vectors) + **Sparse BM25** scoring fused via **Reciprocal Rank Fusion (RRF)**.
   - Built-in SQLite vector store out-of-the-box, plus optional **Qdrant** REST integration (`QDRANT_URL`).
3. **Human-in-the-Loop (HITL) Interrupt & Resume (`src/aegis_secops/engine/policy.py`, `src/aegis_secops/memory/store.py`)**
   - When `--hitl` / `AEGIS_HITL_APPROVAL=true` is enabled, high-impact actions (destructive commands, firewall CLI tools, outbound webhooks) pause execution, save a SQLite state checkpoint, and wait for approval via CLI (`resume <run_id> --approve`) or REST (`POST /runs/{run_id}/approve`).
4. **Multi-Provider Native Tool Calling (`src/aegis_secops/llm/`)**
   - **OpenAI**, **Anthropic Claude**, **Google Gemini**, and **OpenAI-compatible endpoints** (Ollama, vLLM, OpenRouter).
5. **Model Context Protocol (MCP) Server (`src/aegis_secops/mcp_server.py`)**
   - JSON-RPC 2.0 stdio server exposing `perceive_environment`, `hybrid_rag_search`, `read_workspace_file`, and `run_secops_workflow`.
6. **FastAPI REST + Webhook Service & Docker (`src/aegis_secops/api/app.py`, `Dockerfile`, `docker-compose.yml`)**
   - Endpoints: `GET /health`, `GET /perceive`, `POST /rag/ingest`, `POST /rag/query`, `POST /agent/run`, `POST /webhook/ingest`, `GET /runs`, `GET /runs/{run_id}`, `POST /runs/{run_id}/approve`.
   - Includes a zero-dependency stdlib HTTP fallback so `serve` works even before installing FastAPI/uvicorn.

---

## Installation Steps

### Prerequisites
- **Python 3.10+** (verified on Python 3.13.1)
- An API key for **OpenAI**, **Google Gemini**, or **Anthropic** (or a local **Ollama** server)
- Optional: Docker & Docker Compose (for containerized API + Qdrant deployment)

### 1. Extract the ZIP / Clone Repository
```bash
unzip aegis-secops-agent.zip
cd aegis-secops-agent
```

### 2. Create a Virtual Environment & Install
```bash
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows PowerShell

# Install full API (FastAPI + uvicorn + pytest)
pip install -e ".[api,dev]"
```
> **Zero-Install Option:** The core multi-agent engine, Hybrid RAG, MCP server, and fallback HTTP server require zero external packages. You can run directly via `python3 run.py ...` without running `pip install`.

### 3. Configure Environment Variables
```bash
cp .env.example .env
```
Edit `.env` with your chosen provider:

```env
# Example: OpenAI
AEGIS_PROVIDER=openai
AEGIS_MODEL=gpt-4o
OPENAI_API_KEY=sk-...

# Example: Anthropic Claude
# AEGIS_PROVIDER=anthropic
# AEGIS_MODEL=claude-sonnet-4-20250514
# ANTHROPIC_API_KEY=sk-ant-...

# Example: Google Gemini
# AEGIS_PROVIDER=gemini
# AEGIS_MODEL=gemini-2.5-flash
# GEMINI_API_KEY=AIza...

# Example: Local Ollama
# AEGIS_PROVIDER=openai_compatible
# AEGIS_MODEL=qwen2.5-coder
# AEGIS_BASE_URL=http://localhost:11434/v1
```

### 4. Verify Configuration
```bash
python3 run.py doctor
```

---

## Usage Examples

### 1. Run Autonomous SecOps & Compliance Triage on Sample Workspace
The included `sample_workspace/` contains realistic `pfsense_auth.log` and `fortigate_policy_snapshot.json` files, and `knowledge_base/` contains DPDP Act 2023, ISO 27001, and Zero Trust references:

```bash
python3 run.py run -w ./sample_workspace --kb-dir ./knowledge_base \
  "Audit the logs and FortiGate policy snapshot in this workspace, map risks to DPDP Act 2023 and ISO 27001 controls using Hybrid RAG, write reports/audit_report.md, and submit structured findings."
```

### 2. Run with Human-in-the-Loop (HITL) Approval Checkpoints
```bash
python3 run.py run -w ./sample_workspace --hitl --pause-hitl \
  "Investigate suspicious activity and dispatch a webhook alert if critical."

# Inspect and approve the paused checkpoint:
python3 run.py resume <run_id> -w ./sample_workspace --approve
```

### 3. Inspect Environment Perception & Hybrid RAG Directly
```bash
python3 run.py perceive -w ./sample_workspace
python3 run.py rag -w ./sample_workspace ingest ./knowledge_base
python3 run.py rag -w ./sample_workspace search "DPDP Section 8(6) breach notification"
```

### 4. Start the REST & Webhook Server (n8n / SIEM Integration)
```bash
python3 run.py serve -w ./sample_workspace --host 0.0.0.0 --port 8000
```
Trigger an automated triage workflow via webhook:
```bash
curl -X POST http://localhost:8000/webhook/ingest \
  -H "Content-Type: application/json" \
  -d '{"source":"fortigate-60f","event":"wan_ssh_bruteforce","src_ip":"185.220.101.44"}'
```

### 5. Run the MCP Server (stdio JSON-RPC 2.0)
```bash
python3 -m aegis_secops.mcp_server
```

### 6. Deploy with Docker + Qdrant
```bash
docker compose up --build
```

---

## Running Tests & Evaluations

```bash
# Unit & integration tests
python3 -m pytest -v

# Generate labeled synthetic traces, RAG Precision/Recall, and monitoring dashboard
python3 evals/run_eval_and_monitor.py
```

---

## Architecture, Evaluation & Engineering Documentation

- [Architecture Diagram (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md)
- [Sample Run Transcripts & Logs (`docs/SAMPLE_TRANSCRIPTS.md`)](docs/SAMPLE_TRANSCRIPTS.md)
- [Design Decisions & Limitations (`docs/DESIGN_AND_LIMITATIONS.md`)](docs/DESIGN_AND_LIMITATIONS.md)
- [Monitoring Report & Dashboard Output (`docs/MONITORING_REPORT.md`)](docs/MONITORING_REPORT.md)
- [Evaluation Approach, Precision/Recall & Production Readiness (`docs/EVALUATION_AND_PRODUCTION.md`)](docs/EVALUATION_AND_PRODUCTION.md)
- [Labeled Synthetic Traces (`evals/labeled_test_traces.jsonl`)](evals/labeled_test_traces.jsonl) & [Dashboard JSON (`evals/monitoring_dashboard.json`)](evals/monitoring_dashboard.json)

---

## Creating Your GitHub Repository from This ZIP

```bash
unzip aegis-secops-agent.zip
cd aegis-secops-agent
git init
git add .
git commit -m "Initial commit: Aegis SecOps & GRC autonomous multi-agent system"
git branch -M main
git remote add origin https://github.com/<your-username>/aegis-secops-agent.git
git push -u origin main
```

---

## Project Structure

```text
aegis-secops-agent/
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
├── run.py
├── .env.example
├── knowledge_base/
│   ├── dpdp_act_2023_summary.md
│   ├── iso27001_controls.md
│   └── zerotrust_pfsense_fortigate.md
├── sample_workspace/
│   ├── configs/fortigate_policy_snapshot.json
│   └── logs/pfsense_auth.log
├── src/aegis_secops/
│   ├── api/app.py                  # FastAPI + stdlib REST & Webhook API
│   ├── engine/
│   │   ├── agent.py                # Multi-agent StateGraph orchestrator + HITL
│   │   ├── policy.py               # Path jail, command safety, HITL, loop guard
│   │   └── prompts.py              # Role prompts (supervisor, soc_analyst, grc_rag, report)
│   ├── llm/                        # OpenAI, Gemini, Anthropic & Embedding clients
│   ├── memory/store.py             # Episodic memory + HITL run checkpoint store
│   ├── orchestration/graph.py      # LangGraph-style typed StateGraph engine
│   ├── perception/perceptor.py     # Workspace, log/alert, git & delta perception
│   ├── rag/pipeline.py             # Hybrid RAG (Dense + BM25 + RRF + Qdrant)
│   ├── tools/                      # Filesystem, shell, webhook/web, RAG & routing tools
│   ├── cli.py                      # CLI (`run`, `resume`, `perceive`, `rag`, `memory`, `serve`, `doctor`)
│   ├── config.py                   # `.env` & environment configuration
│   ├── mcp_server.py               # Model Context Protocol (MCP) stdio server
│   └── models.py                   # Domain dataclasses & StructuredFindings schema
└── tests/
    ├── test_api_and_mcp.py
    ├── test_multi_agent_graph.py
    ├── test_perception.py
    ├── test_policy.py
    └── test_rag_and_memory.py
```

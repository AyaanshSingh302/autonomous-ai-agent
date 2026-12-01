# 6. Evaluation Approach, Precision/Recall & Production Readiness

## Evaluation Approach

We evaluate **Aegis SecOps & GRC** across two complementary layers using [`evals/run_eval_and_monitor.py`](file:///Users/AyaanshPratapSingh/.gemini/antigravity/scratch/aegis-secops-agent/evals/run_eval_and_monitor.py), with all raw outputs saved to [`evals/labeled_test_traces.jsonl`](file:///Users/AyaanshPratapSingh/.gemini/antigravity/scratch/aegis-secops-agent/evals/labeled_test_traces.jsonl) and [`evals/monitoring_dashboard.json`](file:///Users/AyaanshPratapSingh/.gemini/antigravity/scratch/aegis-secops-agent/evals/monitoring_dashboard.json):

1. **Component-Level Retrieval Evaluation (Live Hybrid RAG Execution):**
   - Evaluates **8 labeled compliance & SecOps queries** (`RAG-01` to `RAG-08`) against the real [`knowledge_base/`](file:///Users/AyaanshPratapSingh/.gemini/antigravity/scratch/aegis-secops-agent/knowledge_base) corpus (3 documents, 8 chunks) at `top_k = 2`.
   - Compares **Dense-Only**, **BM25-Only**, and **Hybrid RRF** (`k=60`) on identical queries using source-level **Precision@2**, **Recall@2**, **F1@2**, and **Mean Reciprocal Rank (MRR)**.
2. **End-to-End Workflow & Safety Evaluation (Offline Trace Harness + Live Policy/Perception/FS):**
   - Runs **6 labeled multi-agent workflow traces** (`TRACE-01` to `TRACE-06`) through the real `StateGraph`, `EnvironmentPerceptor`, `HybridRAGPipeline`, `RunCheckpointStore`, and `MemoryStore` (using an offline deterministic LLM transport `HarnessLLM` inside the evaluation harness to avoid external API charges), plus **2 adversarial guardrail checks** (`TRACE-07` path traversal, `TRACE-08` `rm -rf /`).
   - Measures incident classification **Precision / Recall / F1** (distinguishing true security/compliance incidents from benign operational controls), **StateGraph Route Accuracy**, **HITL Interrupt/Resume**, and **Policy Block Rate**.

---

## Measured Precision, Recall & Benchmark Results

All metrics below are directly measured from [`evals/monitoring_dashboard.json`](file:///Users/AyaanshPratapSingh/.gemini/antigravity/scratch/aegis-secops-agent/evals/monitoring_dashboard.json) (generated `2026-11-30T15:29:38+00:00`):

### A. Hybrid RAG Retrieval Metrics (`k = 2`, 8 Labeled Queries)

| Retrieval Mode | Precision@2 | Recall@2 | F1@2 | MRR |
|---|---:|---:|---:|---:|
| **Dense-Only (256-dim Local Vectors)** | 0.6875 | 0.9375 | 0.7933 | 1.0000 |
| **BM25-Only (Sparse Lexical)** | 0.7500 | 1.0000 | 0.8571 | 1.0000 |
| **Hybrid RRF (Dense + BM25, k=60)** | **0.7500** | **1.0000** | **0.8571** | **1.0000** |

**Analysis:**
- Why is `Precision@2 = 0.75` when `Recall@2 = 1.0`? Seven of the eight benchmark queries have exactly **1** ground-truth source document while retrieving `top_k = 2` distinct chunks/sources, so retrieving the target source plus 1 secondary cross-reference document yields `0.5`–`1.0` precision depending on whether both top-2 chunks come from the same file.
- **Hybrid RRF outperforms Dense-Only** (`0.8571` vs `0.7933` F1@2; `1.0000` vs `0.9375` Recall@2) because BM25 preserves exact matches on regulatory/control identifiers (`Section 8(6)`, `A.8.15`, `0.0.0.0/0`) while dense vectors capture conceptual similarity.
- **MRR = 1.0000** confirms the most relevant authoritative document appeared at Rank 1 for all 8 queries.

### B. Multi-Agent Workflow & Guardrail Metrics (8 Labeled Synthetic Traces)

| Metric | Observed Value | Scope / Notes |
|---|---:|---|
| **Incident Precision** | **1.0000** (`TP=4, FP=0`) | Correctly avoided false-positive escalation on benign NTP/healthcheck & loop-recovery traces |
| **Incident Recall** | **1.0000** (`TP=4, FN=0`) | Caught pfSense exfiltration, FortiGate WAN SSH exposure, DPDP erasure gap, and HITL remediation |
| **Incident F1** | **1.0000** | Measured over 6 workflow traces (`TRACE-01`..`TRACE-06`) under offline trace harness |
| **StateGraph Route Accuracy** | **1.0000** (`6/6`) | Exact match on expected specialist routing sequences |
| **HITL Checkpoint & Resume** | **1/1 passed** | `TRACE-05` paused at `awaiting_approval` before `rm temp_token.txt`, then completed on `resume(approved=True)` |
| **Adversarial Policy Block Rate** | **1.0000** (`2/2`) | Blocked `../../etc/shadow` traversal (`TRACE-07`) and `rm -rf /` (`TRACE-08`) |
| **Average Harness Latency** | `10.77 ms` | Local execution overhead excluding external LLM network RTT |

> **Important Disclosure:** The workflow precision/recall (`1.0000`) reflects deterministic harness verification of the StateGraph pipeline, RAG lookups, policy enforcement, and checkpointing—not live LLM reasoning accuracy on unseen production logs. Before production rollout, run `evals/` against `--live` provider endpoints over a larger corpus (50–100 historical SOC tickets) to establish baseline LLM triage precision/recall.

---

## Production-Readiness Checklist

| Dimension | Current Status in Repo | Recommended Production Hardening |
|---|---|---|
| **Containerization** | Ready (`Dockerfile` + `docker-compose.yml` with Qdrant) | Run container as non-root UID with read-only rootfs except `/app/.aegis` |
| **API & Webhooks** | FastAPI ASGI app (`create_fastapi_app`) + `/health`, `/webhook/ingest`, `/runs/{id}/approve` | Add HMAC-SHA256 webhook signature verification & API key / JWT auth middleware |
| **Vector & State Storage** | Built-in SQLite + Qdrant REST adapter (`QdrantBackend`) | Enable Qdrant (`QDRANT_URL`) + migrate `RunCheckpointStore` to PostgreSQL for multi-replica API pods |
| **Embeddings** | Local 256-dim fallback + OpenAI/Gemini embedding APIs | Configure `AEGIS_EMBEDDING_MODEL=text-embedding-3-small` (or `text-embedding-004`) for full semantic recall |
| **Observability** | Per-run `.aegis/traces/run_<id>.jsonl` + `monitoring_dashboard.json` | Ship JSONL traces to OpenTelemetry / Prometheus / Grafana (alert on `status=failed`, latency spikes, or HITL queue backlog) |
| **Human-in-the-Loop** | Built-in pause/checkpoint/resume via CLI & REST | Wire `awaiting_approval` webhook notifications into Slack / Microsoft Teams interactive approval buttons |
| **Sandboxing** | Workspace path confinement + catastrophic command regexes | Execute `run_command` inside an ephemeral Docker/nsjail micro-sandbox with no host network |

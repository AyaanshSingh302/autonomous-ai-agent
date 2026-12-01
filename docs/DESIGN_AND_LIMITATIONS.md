# 3. Design Decisions & Limitations

## Key Architectural Design Decisions

### 1. Custom Typed `StateGraph` vs. Heavy Framework Lock-In
- **Decision:** Implemented a lightweight, LangGraph-inspired typed `StateGraph` (`src/aegis_secops/orchestration/graph.py`) with explicit nodes (`perceive`, `supervisor`, `soc_analyst`, `grc_rag`, `report_automation`) and conditional edge routing driven purely by LLM tool calls (`route_to_specialist`, `submit_structured_findings`).
- **Rationale:** Provides full transparency over message serialization, token accounting, HITL state checkpointing, and cross-provider tool-calling parity (OpenAI, Anthropic, Gemini, and Ollama) with zero hidden framework abstractions or dependency bloat.

### 2. Role-Scoped Tool Subsets (`ROLE_TOOL_SETS`)
- **Decision:** Rather than exposing every tool to every prompt turn, each specialist receives only the tools required for its responsibility (e.g., `grc_rag` has `rag_search` and `rag_ingest_file` without shell execution; `soc_analyst` has `read_file`, `search_files`, `run_command`; `report_automation` has `write_file` and `dispatch_webhook`).
- **Rationale:** Reduces prompt token overhead, lowers tool-selection confusion for smaller/local LLMs, and enforces least-privilege separation of duties inside the cognitive loop.

### 3. Hybrid RAG (Dense Embeddings + Sparse BM25 + Reciprocal Rank Fusion)
- **Decision:** Combined normalized dense vector similarity (supporting OpenAI `text-embedding-3-small`, Gemini `text-embedding-004`, Qdrant REST, and a deterministic 256-dim feature-hashed local embedder) with pure-Python BM25 scoring fused via RRF (`k=60`).
- **Rationale:** Cybersecurity & GRC queries mix semantic intent (*"breach notification obligations"*) with exact control/protocol identifiers (*"A.8.15"*, *"Section 8(6)"*, *"0.0.0.0/0"*, *"pfSense"*). Pure dense embeddings—especially lightweight offline ones—often miss exact alphanumeric identifiers, whereas BM25 excels on exact tokens and RRF stabilizes rank fusion without needing brittle score calibration.

### 4. Delta-Aware Environment Perception (`EnvironmentPerceptor`)
- **Decision:** Beyond initial workspace indexing, `EnvironmentPerceptor` hashes workspace files and automatically re-perceives after mutating tool calls (`write_file`, `edit_file`, `run_command`), injecting `created`, `modified`, and `deleted` deltas back into the reasoning context.
- **Rationale:** Ensures the agent verifies real-world side effects (e.g., generated reports, modified configs, removed files) rather than relying solely on tool exit strings.

### 5. Checkpointable HITL Interrupt & Resume
- **Decision:** High-impact operations (`rm`, firewall commands, outbound webhooks) raise `HumanApprovalRequired` when HITL mode is enabled, serializing full conversation messages, plan state, and pending tool arguments into SQLite (`RunCheckpointStore`).
- **Rationale:** Allows asynchronous operator approval through either CLI (`aegis resume <run_id> --approve`) or FastAPI (`POST /runs/{run_id}/approve`) without losing multi-step reasoning state.

### 6. Zero-Dependency Core + Optional FastAPI / Qdrant Production Adapters
- **Decision:** Implemented core HTTP LLM/embedding/Qdrant clients and a stdlib fallback HTTP server using Python's standard library, while exposing a clean FastAPI ASGI factory (`create_fastapi_app`) and `docker-compose.yml` (with Qdrant) for production deployments.
- **Rationale:** The system runs out-of-the-box on any Python 3.10+ machine in seconds, while supporting standard FastAPI/Swagger + Qdrant container stacks when deployed.

---

## Known Limitations

1. **Synthetic Offline Harness vs. Live LLM Variance:** The automated benchmark (`evals/run_eval_and_monitor.py`) validates orchestration, RAG retrieval, policy enforcement, and trace serialization using an offline deterministic transport (`HarnessLLM`) so CI runs offline without API spend. Live LLM runs introduce stochastic latency, rate limits, and occasional malformed tool arguments that must be measured against real workloads.
2. **Local Feature-Hashed Embedder Semantic Ceiling:** When `AEGIS_EMBEDDING_MODEL` is unset, `LocalFeatureEmbedder` uses signed word + character-trigram hashing (`dim=256`). It handles lexical overlap and morphological variants well, but cannot match transformer embeddings (e.g., `text-embedding-3-small`) on pure synonym queries with zero shared n-grams.
3. **Document Format Scope in RAG Ingestion:** The current chunker natively parses UTF-8 text formats (`.md`, `.txt`, `.json`, `.log`, `.csv`, `.yaml`). Binary formats such as scanned PDFs or `.xlsx` spreadsheets require an external parser (e.g., `pypdf`/`unstructured`) before ingestion.
4. **Regex-Based Command Guardrails:** `AutonomyPolicy` blocks known catastrophic shell patterns (`rm -rf /`, `mkfs`, raw `/dev/` writes, fork bombs) and gates destructive patterns, but shell-level static regexes are not a substitute for OS-level container/seccomp isolation when running untrusted commands.
5. **Single-Process SQLite Concurrency:** SQLite checkpoint and RAG stores are ideal for single-node deployments and prototypes, whereas multi-worker horizontal API scaling should move checkpoints to PostgreSQL and vectors to Qdrant (`QDRANT_URL`).

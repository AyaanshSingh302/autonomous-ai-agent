"""FastAPI REST & Webhook service with zero-dependency HTTP server fallback."""

from __future__ import annotations

import json
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from aegis_secops import __version__
from aegis_secops.config import AegisConfig
from aegis_secops.engine.agent import AegisMultiAgentOrchestrator
from aegis_secops.llm.base import LLMProvider
from aegis_secops.memory.store import RunCheckpointStore
from aegis_secops.perception.perceptor import EnvironmentPerceptor
from aegis_secops.rag.pipeline import HybridRAGPipeline


class AegisAPIService:
    """Framework-agnostic handler logic shared by FastAPI and stdlib HTTP server."""

    def __init__(self, config: AegisConfig, llm: LLMProvider | None = None) -> None:
        self.config = config
        self.llm = llm
        state_dir = config.state_dir or (config.workspace / ".aegis")
        self.perceptor = EnvironmentPerceptor(config.workspace)
        self.rag = HybridRAGPipeline(db_path=state_dir / "rag.db")
        self.checkpoints = RunCheckpointStore(state_dir / "checkpoints.db")
        if self.rag.count_chunks() == 0 and config.kb_dir and config.kb_dir.is_dir():
            self.rag.ingest_directory(config.kb_dir)

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "provider": self.config.provider,
            "model": self.config.model,
            "workspace": str(self.config.workspace),
            "rag_chunks": self.rag.count_chunks(),
        }

    def perceive(self) -> dict[str, Any]:
        snap = self.perceptor.perceive()
        return {
            "timestamp": snap.timestamp,
            "workspace_root": snap.workspace_root,
            "git_branch": snap.git_branch,
            "file_count": snap.file_count,
            "log_files": snap.log_files,
            "files_preview": snap.files_preview,
        }

    def rag_ingest(self, payload: dict[str, Any]) -> dict[str, Any]:
        directory = payload.get("directory")
        if directory:
            stats = self.rag.ingest_directory(Path(directory).resolve())
            return {"ingested": stats}
        source = str(payload.get("source", "api_upload"))
        title = str(payload.get("title", source))
        text = str(payload.get("text", ""))
        chunks = self.rag.ingest_text(source=source, title=title, text=text)
        return {"ingested_chunks": chunks, "source": source}

    def rag_query(self, payload: dict[str, Any]) -> dict[str, Any]:
        query = str(payload.get("query", "")).strip()
        top_k = int(payload.get("top_k") or 4)
        hits = self.rag.search(query, top_k=top_k)
        return {
            "query": query,
            "results": [
                {
                    "chunk_id": h.chunk_id,
                    "source": h.source,
                    "title": h.title,
                    "rrf_score": h.rrf_score,
                    "dense_score": h.dense_score,
                    "bm25_score": h.bm25_score,
                    "content": h.content,
                }
                for h in hits
            ],
        }

    def run_agent(self, payload: dict[str, Any]) -> dict[str, Any]:
        goal = str(payload.get("goal", "")).strip()
        if not goal:
            raise ValueError("'goal' is required.")
        orch = AegisMultiAgentOrchestrator(self.config, llm=self.llm)
        result = orch.run(goal)
        return result.to_dict()

    def ingest_webhook(self, payload: dict[str, Any]) -> dict[str, Any]:
        source = str(payload.get("source", "external_webhook"))
        event_name = str(payload.get("event", "security_alert"))
        goal = (
            f"Autonomous triage for incoming webhook event '{event_name}' from '{source}'. "
            f"Inspect workspace context, correlate relevant compliance/SOC playbooks via RAG, "
            f"generate a remediation assessment, and submit structured findings.\n\n"
            f"Webhook Payload:\n{json.dumps(payload, indent=2)}"
        )
        orch = AegisMultiAgentOrchestrator(self.config, llm=self.llm)
        result = orch.run(goal)
        return result.to_dict()

    def list_runs(self) -> dict[str, Any]:
        return {"runs": self.checkpoints.list_runs()}

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        return self.checkpoints.load(run_id)

    def approve_run(self, run_id: str, approved: bool) -> dict[str, Any]:
        orch = AegisMultiAgentOrchestrator(self.config, llm=self.llm)
        result = orch.resume(run_id, approved=approved)
        return result.to_dict()


def create_fastapi_app(config: AegisConfig | None = None):
    """Build a FastAPI ASGI application if fastapi is installed."""
    from fastapi import FastAPI, HTTPException  # type: ignore
    from pydantic import BaseModel, Field  # type: ignore

    cfg = config or AegisConfig.from_env()
    service = AegisAPIService(cfg)

    class RunRequest(BaseModel):
        goal: str = Field(..., min_length=1)

    class RAGQueryRequest(BaseModel):
        query: str = Field(..., min_length=1)
        top_k: int = 4

    class RAGIngestRequest(BaseModel):
        source: str = "api_doc"
        title: str = "Uploaded Document"
        text: str = ""
        directory: str | None = None

    class ApprovalRequest(BaseModel):
        approved: bool = True

    app = FastAPI(
        title="Aegis SecOps & GRC Multi-Agent API",
        version=__version__,
        description="Autonomous multi-agent security operations, Hybrid RAG, HITL, and webhook orchestration API.",
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return service.health()

    @app.get("/perceive")
    def perceive() -> dict[str, Any]:
        return service.perceive()

    @app.post("/rag/ingest")
    def rag_ingest(body: RAGIngestRequest) -> dict[str, Any]:
        return service.rag_ingest(body.model_dump())

    @app.post("/rag/query")
    def rag_query(body: RAGQueryRequest) -> dict[str, Any]:
        return service.rag_query(body.model_dump())

    @app.post("/agent/run")
    def run_agent(body: RunRequest) -> dict[str, Any]:
        try:
            return service.run_agent(body.model_dump())
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/webhook/ingest")
    def webhook_ingest(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return service.ingest_webhook(payload)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/runs")
    def list_runs() -> dict[str, Any]:
        return service.list_runs()

    @app.get("/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        data = service.get_run(run_id)
        if not data:
            raise HTTPException(status_code=404, detail="Run not found")
        return data

    @app.post("/runs/{run_id}/approve")
    def approve_run(run_id: str, body: ApprovalRequest) -> dict[str, Any]:
        try:
            return service.approve_run(run_id, approved=body.approved)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


def serve_http(config: AegisConfig, host: str = "127.0.0.1", port: int = 8000) -> None:
    """Serve REST & Webhook API using uvicorn/FastAPI if available, else stdlib HTTP server."""
    try:
        import uvicorn  # type: ignore

        app = create_fastapi_app(config)
        uvicorn.run(app, host=host, port=port)
        return
    except ImportError:
        pass

    service = AegisAPIService(config)

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, body: dict[str, Any]) -> None:
            encoded = json.dumps(body, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            return json.loads(raw) if raw.strip() else {}

        def do_GET(self) -> None:  # noqa: N802
            path = urllib.parse.urlparse(self.path).path
            if path == "/health":
                self._send_json(HTTPStatus.OK, service.health())
            elif path == "/perceive":
                self._send_json(HTTPStatus.OK, service.perceive())
            elif path == "/runs":
                self._send_json(HTTPStatus.OK, service.list_runs())
            elif path.startswith("/runs/"):
                run_id = path.split("/")[2]
                data = service.get_run(run_id)
                if data:
                    self._send_json(HTTPStatus.OK, data)
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Run not found"})
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            path = urllib.parse.urlparse(self.path).path
            try:
                body = self._read_json()
                if path == "/rag/ingest":
                    self._send_json(HTTPStatus.OK, service.rag_ingest(body))
                elif path == "/rag/query":
                    self._send_json(HTTPStatus.OK, service.rag_query(body))
                elif path == "/agent/run":
                    self._send_json(HTTPStatus.OK, service.run_agent(body))
                elif path == "/webhook/ingest":
                    self._send_json(HTTPStatus.OK, service.ingest_webhook(body))
                elif path.startswith("/runs/") and path.endswith("/approve"):
                    run_id = path.split("/")[2]
                    self._send_json(
                        HTTPStatus.OK,
                        service.approve_run(run_id, approved=bool(body.get("approved", True))),
                    )
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Aegis SecOps HTTP/Webhook API listening on http://{host}:{port} (stdlib mode)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()

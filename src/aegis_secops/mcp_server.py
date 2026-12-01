"""Model Context Protocol (MCP) JSON-RPC 2.0 stdio server for Aegis SecOps tools."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from aegis_secops import __version__
from aegis_secops.config import AegisConfig
from aegis_secops.engine.agent import AegisMultiAgentOrchestrator
from aegis_secops.engine.policy import AutonomyPolicy
from aegis_secops.perception.perceptor import EnvironmentPerceptor
from aegis_secops.rag.pipeline import HybridRAGPipeline


class AegisMCPServer:
    """Exposes perception, Hybrid RAG, file inspection, and workflow execution via MCP."""

    def __init__(self, workspace: Path | None = None) -> None:
        self.config = AegisConfig.from_env(workspace=workspace or Path.cwd())
        state_dir = self.config.state_dir or (self.config.workspace / ".aegis")
        self.perceptor = EnvironmentPerceptor(self.config.workspace)
        self.policy = AutonomyPolicy(self.config.workspace)
        self.rag = HybridRAGPipeline(db_path=state_dir / "rag.db")
        if self.rag.count_chunks() == 0 and self.config.kb_dir and self.config.kb_dir.is_dir():
            self.rag.ingest_directory(self.config.kb_dir)

    def _tool_definitions(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "perceive_environment",
                "description": "Scan the workspace, detected security logs, git status, and runtime tools.",
                "inputSchema": {"type": "object", "properties": {}, "required": []},
            },
            {
                "name": "hybrid_rag_search",
                "description": "Query the Hybrid RAG (Dense + BM25 + RRF) security & compliance knowledge base.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "top_k": {"type": "integer"},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "read_workspace_file",
                "description": "Safely read a log, config, or report inside the confined workspace.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
            {
                "name": "run_secops_workflow",
                "description": "Execute the full autonomous multi-agent StateGraph workflow for a SecOps/GRC goal.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"goal": {"type": "string"}},
                    "required": ["goal"],
                },
            },
        ]

    def _call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        if name == "perceive_environment":
            return self.perceptor.perceive().to_prompt_context()
        if name == "hybrid_rag_search":
            hits = self.rag.search(
                str(arguments.get("query", "")),
                top_k=int(arguments.get("top_k") or 4),
            )
            return json.dumps(
                [
                    {
                        "source": h.source,
                        "title": h.title,
                        "rrf_score": h.rrf_score,
                        "content": h.content,
                    }
                    for h in hits
                ],
                indent=2,
            )
        if name == "read_workspace_file":
            target = self.policy.resolve_workspace_path(str(arguments.get("path", "")))
            return target.read_text(encoding="utf-8", errors="replace")[:15_000]
        if name == "run_secops_workflow":
            orch = AegisMultiAgentOrchestrator(self.config)
            res = orch.run(str(arguments.get("goal", "")))
            return json.dumps(res.to_dict(), indent=2)
        raise ValueError(f"Unknown MCP tool: {name}")

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any] | None:
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        if method == "notifications/initialized":
            return None

        try:
            if method == "initialize":
                result: Any = {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "aegis-secops-mcp", "version": __version__},
                }
            elif method == "tools/list":
                result = {"tools": self._tool_definitions()}
            elif method == "tools/call":
                text = self._call_tool(
                    str(params.get("name", "")), dict(params.get("arguments") or {})
                )
                result = {"content": [{"type": "text", "text": text}]}
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": str(exc)},
            }

    def serve_stdio(self) -> None:
        for line in sys.stdin:
            raw = line.strip()
            if not raw:
                continue
            try:
                req = json.loads(raw)
            except json.JSONDecodeError as exc:
                sys.stdout.write(
                    json.dumps(
                        {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
                    )
                    + "\n"
                )
                sys.stdout.flush()
                continue
            resp = self.handle_request(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()


def main() -> int:
    AegisMCPServer().serve_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

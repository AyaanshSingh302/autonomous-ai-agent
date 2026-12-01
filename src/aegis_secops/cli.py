"""Command-line interface for Aegis SecOps & GRC Multi-Agent System."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from aegis_secops import __version__
from aegis_secops.api.app import serve_http
from aegis_secops.config import AegisConfig
from aegis_secops.engine.agent import AegisMultiAgentOrchestrator
from aegis_secops.llm.base import LLMError
from aegis_secops.memory.store import MemoryStore
from aegis_secops.perception.perceptor import EnvironmentPerceptor
from aegis_secops.rag.pipeline import HybridRAGPipeline

USE_COLOR = sys.stdout.isatty()


def _c(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else text


def _cli_approval(action_type: str, description: str) -> bool:
    print(_c(f"\n[HITL APPROVAL REQUIRED: {action_type}] {description}", "33"))
    return input("Approve? [y/N]: ").strip().lower() in {"y", "yes"}


def _render_event(kind: str, payload: dict[str, Any]) -> None:
    if kind == "perception":
        print(
            _c(
                f"[Perceive] files={payload['file_count']} | logs={payload['log_files']} | kb_chunks={payload['kb_chunks']} | memories={payload['recalled_memories']}",
                "36",
            )
        )
    elif kind == "step_start":
        print(_c(f"\n--- Step {payload['step']}/{payload['max_steps']} [{payload['agent']}] ---", "1;34"))
    elif kind == "route":
        print(_c(f"[StateGraph Route] -> {payload['to']}", "34"))
    elif kind == "thought":
        print(_c(f"[{payload['agent']}]", "35"), payload["content"].strip())
    elif kind == "tool_call":
        args_str = json.dumps(payload["arguments"], ensure_ascii=False)
        if len(args_str) > 130:
            args_str = args_str[:127] + "..."
        print(_c(f"[Act:{payload['agent']}] {payload['name']}({args_str})", "33"))
    elif kind == "tool_result":
        tag = _c("OK", "32") if payload["success"] else _c("ERR", "31")
        preview = payload["preview"].replace("\n", " ")
        if len(preview) > 130:
            preview = preview[:127] + "..."
        print(f"  -> [{tag}] {preview}")
    elif kind == "perception_delta":
        print(_c("[Perceive Delta]", "36"), ", ".join(payload["changes"]))
    elif kind == "reflection":
        print(_c("[Reflect]", "31"), payload["message"])
    elif kind == "hitl_paused":
        print(_c(f"\n[HITL PAUSED] run_id={payload['run_id']}: {payload['description']}", "33"))


def _print_result(result: Any) -> None:
    print("\n" + _c("=" * 64, "1"))
    color = "32" if result.status == "completed" else ("33" if result.status == "awaiting_approval" else "31")
    print(
        f"Run ID: {result.run_id} | Status: {_c(result.status.upper(), color)} | "
        f"Steps: {result.steps_taken} | Tokens: {result.total_tokens}"
    )
    print(f"Route Path: {' -> '.join(result.route_history)}")
    if result.plan:
        print("\nExecution Plan:")
        for s in result.plan:
            print(f"  - [{s.status}] ({s.owner}) {s.id}: {s.title}")
    if result.status == "awaiting_approval" and result.pending_approval:
        print(f"\nPending Approval: {result.pending_approval.description}")
        print(f"Resume with: python3 run.py resume {result.run_id} --approve")
    else:
        print("\nStructured Findings:")
        print(json.dumps(result.findings.to_dict(), indent=2))
    if result.trace_path:
        print(f"\nTrace Log: {result.trace_path}")


def _cmd_run(args: argparse.Namespace) -> int:
    goal = " ".join(args.goal).strip()
    if not goal:
        print("Error: supply a goal.", file=sys.stderr)
        return 2
    try:
        cfg = AegisConfig.from_env(
            workspace=Path(args.workspace),
            kb_dir=Path(args.kb_dir).resolve() if args.kb_dir else None,
            provider_override=args.provider,
            model_override=args.model,
            base_url_override=args.base_url,
            max_steps_override=args.max_steps,
        )
        cfg.allow_shell = not args.no_shell
        cfg.allow_web = not args.no_web
        cfg.hitl_approval = args.hitl
        cfg.validate()
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    print(_c(f"Aegis SecOps & GRC Agent v{__version__}", "1;37"))
    print(f"Provider: {cfg.provider} | Model: {cfg.model} | Workspace: {cfg.workspace}\n")

    orch = AegisMultiAgentOrchestrator(
        config=cfg,
        approval_callback=_cli_approval if (cfg.hitl_approval and not args.pause_hitl) else None,
        on_event=None if args.quiet else _render_event,
    )
    try:
        result = orch.run(goal)
    except LLMError as exc:
        print(_c(f"LLM Error: {exc}", "31"), file=sys.stderr)
        return 1
    _print_result(result)
    return 0 if result.status in {"completed", "awaiting_approval"} else 1


def _cmd_resume(args: argparse.Namespace) -> int:
    cfg = AegisConfig.from_env(workspace=Path(args.workspace))
    cfg.validate()
    orch = AegisMultiAgentOrchestrator(config=cfg, on_event=_render_event)
    result = orch.resume(args.run_id, approved=args.approve)
    _print_result(result)
    return 0 if result.status in {"completed", "awaiting_approval"} else 1


def _cmd_perceive(args: argparse.Namespace) -> int:
    print(EnvironmentPerceptor(Path(args.workspace)).perceive().to_prompt_context())
    return 0


def _cmd_rag(args: argparse.Namespace) -> int:
    cfg = AegisConfig.from_env(workspace=Path(args.workspace))
    state_dir = cfg.state_dir or (cfg.workspace / ".aegis")
    rag = HybridRAGPipeline(db_path=state_dir / "rag.db")
    if args.rag_action == "ingest":
        target = Path(args.path).resolve()
        if target.is_dir():
            stats = rag.ingest_directory(target)
            print(f"Ingested {stats['files']} files ({stats['chunks']} chunks).")
        elif target.is_file():
            cnt = rag.ingest_text(target.name, target.stem, target.read_text(encoding="utf-8", errors="replace"))
            print(f"Ingested {cnt} chunks from {target.name}.")
        else:
            print(f"Path not found: {target}", file=sys.stderr)
            return 1
        return 0
    if args.rag_action == "search":
        hits = rag.search(args.query, top_k=args.top_k)
        for idx, h in enumerate(hits, start=1):
            print(f"[{idx}] {h.source} (RRF={h.rrf_score}, dense={h.dense_score}, bm25={h.bm25_score})")
            print(f"    {h.content[:220].replace(chr(10), ' ')}\n")
        return 0
    return 1


def _cmd_memory(args: argparse.Namespace) -> int:
    ws = Path(args.workspace).resolve()
    store = MemoryStore(ws / ".aegis" / "memory.db")
    if args.memory_action == "list":
        for item in store.recent(args.limit):
            print(f"#{item.id} [{item.kind}] ({item.created_at}) {item.goal} -> {item.summary}")
    elif args.memory_action == "search":
        for item in store.search(args.query, top_k=args.limit):
            print(f"#{item.id} (sim={item.similarity:.2f}) [{item.kind}] {item.goal} -> {item.summary}")
    elif args.memory_action == "clear":
        print(f"Cleared {store.clear()} memories.")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    cfg = AegisConfig.from_env(workspace=Path(args.workspace))
    serve_http(cfg, host=args.host, port=args.port)
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    try:
        cfg = AegisConfig.from_env(
            workspace=Path(args.workspace),
            provider_override=args.provider,
            model_override=args.model,
            base_url_override=args.base_url,
        )
        cfg.validate()
        print("Aegis Doctor Check: OK")
        print(f"  Provider  : {cfg.provider}")
        print(f"  Model     : {cfg.model}")
        print(f"  Workspace : {cfg.workspace}")
        print(f"  KB Dir    : {cfg.kb_dir or 'none'}")
        print(f"  Qdrant    : {cfg.qdrant_url or 'built-in SQLite Hybrid Vector Store'}")
        return 0
    except ValueError as exc:
        print(f"Doctor check failed: {exc}", file=sys.stderr)
        return 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="aegis", description="Aegis SecOps & GRC Autonomous Multi-Agent CLI")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run the multi-agent StateGraph workflow on a goal.")
    run_p.add_argument("goal", nargs="+")
    run_p.add_argument("-w", "--workspace", default=".")
    run_p.add_argument("--kb-dir", help="Knowledge base directory to index for Hybrid RAG.")
    run_p.add_argument("-p", "--provider", choices=["openai", "gemini", "anthropic", "openai_compatible"])
    run_p.add_argument("-m", "--model")
    run_p.add_argument("--base-url")
    run_p.add_argument("--max-steps", type=int)
    run_p.add_argument("--no-shell", action="store_true")
    run_p.add_argument("--no-web", action="store_true")
    run_p.add_argument("--hitl", action="store_true", help="Require Human-in-the-Loop approval for high-impact actions.")
    run_p.add_argument("--pause-hitl", action="store_true", help="Pause & checkpoint instead of prompting interactively.")
    run_p.add_argument("-q", "--quiet", action="store_true")
    run_p.set_defaults(func=_cmd_run)

    res_p = sub.add_parser("resume", help="Resume a HITL-paused workflow run.")
    res_p.add_argument("run_id")
    res_p.add_argument("-w", "--workspace", default=".")
    grp = res_p.add_mutually_exclusive_group(required=True)
    grp.add_argument("--approve", action="store_true")
    grp.add_argument("--deny", action="store_true")
    res_p.set_defaults(func=_cmd_resume)

    perc_p = sub.add_parser("perceive", help="Inspect live workspace and log perception.")
    perc_p.add_argument("-w", "--workspace", default=".")
    perc_p.set_defaults(func=_cmd_perceive)

    rag_p = sub.add_parser("rag", help="Manage and query the Hybrid RAG knowledge base.")
    rag_p.add_argument("-w", "--workspace", default=".")
    rag_sub = rag_p.add_subparsers(dest="rag_action", required=True)
    rag_ing = rag_sub.add_parser("ingest", help="Ingest a file or directory into Hybrid RAG.")
    rag_ing.add_argument("path")
    rag_q = rag_sub.add_parser("search", help="Run Hybrid Dense + BM25 + RRF search.")
    rag_q.add_argument("query")
    rag_q.add_argument("--top-k", type=int, default=4)
    rag_p.set_defaults(func=_cmd_rag)

    mem_p = sub.add_parser("memory", help="Inspect or clear episodic memories.")
    mem_p.add_argument("-w", "--workspace", default=".")
    mem_sub = mem_p.add_subparsers(dest="memory_action", required=True)
    ml = mem_sub.add_parser("list")
    ml.add_argument("--limit", type=int, default=10)
    ms = mem_sub.add_parser("search")
    ms.add_argument("query")
    ms.add_argument("--limit", type=int, default=5)
    mem_sub.add_parser("clear")
    mem_p.set_defaults(func=_cmd_memory)

    srv_p = sub.add_parser("serve", help="Start FastAPI / HTTP REST & Webhook server.")
    srv_p.add_argument("-w", "--workspace", default=".")
    srv_p.add_argument("--host", default="127.0.0.1")
    srv_p.add_argument("--port", type=int, default=8000)
    srv_p.set_defaults(func=_cmd_serve)

    doc_p = sub.add_parser("doctor", help="Verify provider credentials and setup.")
    doc_p.add_argument("-w", "--workspace", default=".")
    doc_p.add_argument("-p", "--provider", choices=["openai", "gemini", "anthropic", "openai_compatible"])
    doc_p.add_argument("-m", "--model")
    doc_p.add_argument("--base-url")
    doc_p.set_defaults(func=_cmd_doctor)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

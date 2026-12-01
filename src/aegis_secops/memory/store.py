"""SQLite episodic memory with vector similarity and workflow state checkpoints."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from aegis_secops.llm.base import LocalFeatureEmbedder
from aegis_secops.models import MemoryEntry
from aegis_secops.rag.pipeline import cosine_similarity


class MemoryStore:
    """Stores past incidents, compliance findings, and lessons in SQLite."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._embedder = LocalFeatureEmbedder(dim=192)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    goal TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    outcome TEXT NOT NULL DEFAULT '',
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    vector_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def add(
        self,
        kind: str,
        goal: str,
        summary: str,
        outcome: str = "",
        tags: list[str] | None = None,
    ) -> MemoryEntry:
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        clean_tags = [t.strip() for t in (tags or []) if t.strip()]
        vector = self._embedder.embed(" ".join([goal, summary, outcome, " ".join(clean_tags)]))
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO memories (created_at, kind, goal, summary, outcome, tags_json, vector_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (created_at, kind, goal, summary, outcome, json.dumps(clean_tags), json.dumps(vector)),
            )
            conn.commit()
            entry_id = cur.lastrowid

        return MemoryEntry(
            id=entry_id,
            created_at=created_at,
            kind=kind,  # type: ignore[arg-type]
            goal=goal,
            summary=summary,
            outcome=outcome,
            tags=clean_tags,
            similarity=1.0,
        )

    def search(self, query: str, top_k: int = 5, min_similarity: float = 0.08) -> list[MemoryEntry]:
        q_vec = self._embedder.embed(query)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, created_at, kind, goal, summary, outcome, tags_json, vector_json FROM memories"
            ).fetchall()

        scored: list[MemoryEntry] = []
        for row in rows:
            sim = cosine_similarity(q_vec, json.loads(row[7]))
            if sim < min_similarity:
                continue
            scored.append(
                MemoryEntry(
                    id=row[0],
                    created_at=row[1],
                    kind=row[2],
                    goal=row[3],
                    summary=row[4],
                    outcome=row[5],
                    tags=json.loads(row[6]),
                    similarity=round(sim, 4),
                )
            )
        scored.sort(key=lambda e: e.similarity, reverse=True)
        return scored[:top_k]

    def recent(self, limit: int = 10) -> list[MemoryEntry]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, created_at, kind, goal, summary, outcome, tags_json FROM memories ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            MemoryEntry(
                id=row[0],
                created_at=row[1],
                kind=row[2],
                goal=row[3],
                summary=row[4],
                outcome=row[5],
                tags=json.loads(row[6]),
            )
            for row in rows
        ]

    def clear(self) -> int:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM memories")
            conn.commit()
            return cur.rowcount or 0


class RunCheckpointStore:
    """Persists multi-agent workflow state and HITL approval checkpoints."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS workflow_runs (
                    run_id TEXT PRIMARY KEY,
                    updated_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    goal TEXT NOT NULL,
                    state_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save(self, run_id: str, status: str, goal: str, state_payload: dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO workflow_runs (run_id, updated_at, status, goal, state_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (run_id, now, status, goal, json.dumps(state_payload, default=str)),
            )
            conn.commit()

    def load(self, run_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT state_json FROM workflow_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT run_id, updated_at, status, goal FROM workflow_runs ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {"run_id": r[0], "updated_at": r[1], "status": r[2], "goal": r[3]}
            for r in rows
        ]

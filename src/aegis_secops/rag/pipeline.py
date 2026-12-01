"""Hybrid RAG: chunking, dense embeddings, BM25 sparse scoring, RRF, and optional Qdrant."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from aegis_secops.llm.base import EmbeddingProvider, LocalFeatureEmbedder, request_json
from aegis_secops.models import RAGChunk

WORD_RE = re.compile(r"[a-z0-9_.-]+")
SUPPORTED_KB_EXTENSIONS = {".md", ".txt", ".json", ".log", ".csv", ".yaml", ".yml"}


def tokenize(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


def chunk_text(
    text: str,
    source: str,
    title: str,
    chunk_size: int = 750,
    overlap: int = 120,
) -> list[dict[str, Any]]:
    """Split document text into overlapping chunks preserving paragraph boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    chunks: list[dict[str, Any]] = []
    buffer = ""

    for para in paragraphs:
        if len(buffer) + len(para) + 2 <= chunk_size:
            buffer = f"{buffer}\n\n{para}".strip()
        else:
            if buffer:
                chunks.append({"source": source, "title": title, "content": buffer})
                tail = buffer[-overlap:] if overlap > 0 and len(buffer) > overlap else ""
                buffer = f"{tail}\n\n{para}".strip() if tail else para
            else:
                for start in range(0, len(para), max(1, chunk_size - overlap)):
                    chunks.append(
                        {
                            "source": source,
                            "title": title,
                            "content": para[start : start + chunk_size],
                        }
                    )
                buffer = ""

    if buffer:
        chunks.append({"source": source, "title": title, "content": buffer})
    return chunks


class QdrantBackend:
    """Minimal Qdrant REST client for storing and searching dense embeddings."""

    def __init__(
        self,
        url: str,
        collection: str = "aegis_knowledge",
        api_key: str = "",
    ) -> None:
        self.url = url.rstrip("/")
        self.collection = collection
        self.headers: dict[str, str] = {}
        if api_key:
            self.headers["api-key"] = api_key

    def ensure_collection(self, vector_size: int) -> None:
        try:
            request_json(
                "PUT",
                f"{self.url}/collections/{self.collection}",
                headers=self.headers,
                payload={"vectors": {"size": vector_size, "distance": "Cosine"}},
                timeout_s=10.0,
                max_retries=1,
            )
        except Exception:
            pass

    def upsert(self, chunk_id: str, vector: list[float], payload: dict[str, Any]) -> None:
        point_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))
        request_json(
            "PUT",
            f"{self.url}/collections/{self.collection}/points?wait=true",
            headers=self.headers,
            payload={
                "points": [{"id": point_uuid, "vector": vector, "payload": {**payload, "chunk_id": chunk_id}}]
            },
            timeout_s=15.0,
            max_retries=2,
        )

    def search(self, query_vector: list[float], top_k: int = 8) -> list[tuple[str, float]]:
        data = request_json(
            "POST",
            f"{self.url}/collections/{self.collection}/points/search",
            headers=self.headers,
            payload={"vector": query_vector, "limit": top_k, "with_payload": True},
            timeout_s=15.0,
            max_retries=2,
        )
        results = data.get("result") or []
        hits: list[tuple[str, float]] = []
        for item in results:
            payload = item.get("payload") or {}
            cid = str(payload.get("chunk_id") or item.get("id"))
            hits.append((cid, float(item.get("score", 0.0))))
        return hits


class HybridRAGPipeline:
    """Hybrid Dense + Sparse BM25 retrieval pipeline with Reciprocal Rank Fusion."""

    def __init__(
        self,
        db_path: Path,
        embedder: EmbeddingProvider | None = None,
        qdrant: QdrantBackend | None = None,
    ) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder: EmbeddingProvider = embedder or LocalFeatureEmbedder(dim=256)
        self.qdrant = qdrant
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rag_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tokens_json TEXT NOT NULL,
                    vector_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                )
                """
            )
            conn.commit()

    def count_chunks(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM rag_chunks").fetchone()
            return int(row[0]) if row else 0

    def ingest_text(
        self,
        source: str,
        title: str,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Chunk, embed, and index a document into SQLite (and Qdrant if configured)."""
        raw_chunks = chunk_text(text, source=source, title=title)
        if not raw_chunks:
            return 0

        if self.qdrant:
            self.qdrant.ensure_collection(self.embedder.dimension)

        inserted = 0
        with self._connect() as conn:
            for idx, item in enumerate(raw_chunks):
                cid = hashlib.sha256(f"{source}:{idx}:{item['content']}".encode("utf-8")).hexdigest()[:20]
                tokens = tokenize(f"{title} {item['content']}")
                vector = self.embedder.embed(f"{title}\n{item['content']}")
                meta = {**(metadata or {}), "chunk_index": idx}

                conn.execute(
                    """
                    INSERT OR REPLACE INTO rag_chunks
                    (chunk_id, source, title, content, tokens_json, vector_json, metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cid,
                        source,
                        title,
                        item["content"],
                        json.dumps(tokens),
                        json.dumps(vector),
                        json.dumps(meta),
                    ),
                )
                if self.qdrant:
                    try:
                        self.qdrant.upsert(
                            cid,
                            vector,
                            {"source": source, "title": title, "content": item["content"]},
                        )
                    except Exception:
                        pass
                inserted += 1
            conn.commit()
        return inserted

    def ingest_directory(self, directory: Path) -> dict[str, int]:
        """Recursively ingest supported knowledge base files from a directory."""
        if not directory.is_dir():
            return {"files": 0, "chunks": 0}
        files_count = 0
        chunks_count = 0
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_KB_EXTENSIONS:
                continue
            rel = path.relative_to(directory).as_posix()
            text = path.read_text(encoding="utf-8", errors="replace")
            added = self.ingest_text(
                source=rel,
                title=path.stem.replace("_", " ").replace("-", " ").title(),
                text=text,
                metadata={"path": str(path)},
            )
            if added:
                files_count += 1
                chunks_count += added
        return {"files": files_count, "chunks": chunks_count}

    def search(self, query: str, top_k: int = 5) -> list[RAGChunk]:
        """Run Hybrid Search (Dense cosine/Qdrant + Sparse BM25) fused via RRF."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT chunk_id, source, title, content, tokens_json, vector_json, metadata_json FROM rag_chunks"
            ).fetchall()

        if not rows:
            return []

        q_tokens = tokenize(query)
        q_vec = self.embedder.embed(query)

        docs: list[dict[str, Any]] = []
        df: Counter[str] = Counter()
        total_len = 0

        for row in rows:
            tokens = json.loads(row[4])
            total_len += len(tokens)
            for tok in set(tokens):
                df[tok] += 1
            docs.append(
                {
                    "chunk_id": row[0],
                    "source": row[1],
                    "title": row[2],
                    "content": row[3],
                    "tokens": tokens,
                    "tf": Counter(tokens),
                    "vector": json.loads(row[5]),
                    "metadata": json.loads(row[6]),
                }
            )

        n_docs = len(docs)
        avgdl = total_len / max(1, n_docs)
        k1, b = 1.5, 0.75

        qdrant_scores: dict[str, float] = {}
        if self.qdrant:
            try:
                for cid, score in self.qdrant.search(q_vec, top_k=max(top_k * 2, 10)):
                    qdrant_scores[cid] = score
            except Exception:
                qdrant_scores = {}

        for doc in docs:
            # BM25 score
            dl = len(doc["tokens"])
            bm25 = 0.0
            for qt in q_tokens:
                freq = doc["tf"].get(qt, 0)
                if freq == 0:
                    continue
                n_q = df.get(qt, 0)
                idf = math.log((n_docs - n_q + 0.5) / (n_q + 0.5) + 1.0)
                denom = freq + k1 * (1.0 - b + b * (dl / max(1.0, avgdl)))
                bm25 += idf * ((freq * (k1 + 1.0)) / max(1e-9, denom))
            doc["bm25"] = bm25

            # Dense score (Qdrant if available else local cosine)
            cid = doc["chunk_id"]
            if cid in qdrant_scores:
                doc["dense"] = qdrant_scores[cid]
            else:
                doc["dense"] = cosine_similarity(q_vec, doc["vector"])

        dense_ranked = sorted(docs, key=lambda d: d["dense"], reverse=True)
        bm25_ranked = sorted(docs, key=lambda d: d["bm25"], reverse=True)

        rrf_k = 60.0
        rrf_scores: dict[str, float] = {}
        for rank, doc in enumerate(dense_ranked, start=1):
            cid = doc["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
        for rank, doc in enumerate(bm25_ranked, start=1):
            if doc["bm25"] > 0.0:
                cid = doc["chunk_id"]
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

        by_id = {d["chunk_id"]: d for d in docs}
        sorted_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)

        results: list[RAGChunk] = []
        for cid in sorted_ids[:top_k]:
            d = by_id[cid]
            results.append(
                RAGChunk(
                    chunk_id=cid,
                    source=d["source"],
                    title=d["title"],
                    content=d["content"],
                    dense_score=round(float(d["dense"]), 4),
                    bm25_score=round(float(d["bm25"]), 4),
                    rrf_score=round(float(rrf_scores[cid]), 5),
                    metadata=d["metadata"],
                )
            )
        return results

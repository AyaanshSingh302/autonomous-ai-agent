"""Tests for Hybrid RAG (Dense + BM25 + RRF) and episodic MemoryStore."""

from pathlib import Path

from aegis_secops.memory.store import MemoryStore
from aegis_secops.rag.pipeline import HybridRAGPipeline


def test_hybrid_rag_ingests_and_ranks_compliance_docs(tmp_path: Path) -> None:
    kb_dir = Path(__file__).resolve().parents[1] / "knowledge_base"
    rag = HybridRAGPipeline(db_path=tmp_path / "rag.db")
    stats = rag.ingest_directory(kb_dir)
    assert stats["files"] == 3
    assert stats["chunks"] >= 3

    dpdp_hits = rag.search("DPDP Act Section 8(6) personal data breach notification", top_k=2)
    assert dpdp_hits
    assert "dpdp" in dpdp_hits[0].source.lower()
    assert dpdp_hits[0].rrf_score > 0

    fw_hits = rag.search("FortiGate pfSense WAN SSH 0.0.0.0/0 Zero Trust", top_k=2)
    assert fw_hits
    assert "zerotrust" in fw_hits[0].source.lower()


def test_memory_store_add_and_search(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory.db")
    store.add(
        kind="fact",
        goal="Audit FortiGate policy",
        summary="Policy 101 exposed SSH from 0.0.0.0/0 on wan1.",
        outcome="completed",
        tags=["fortigate", "ssh"],
    )
    hits = store.search("FortiGate SSH 0.0.0.0/0", top_k=2)
    assert hits
    assert "Policy 101" in hits[0].summary

"""End-to-end integration tests: ingest -> index -> reload -> ask -> follow-up -> delete."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.fixtures.pdf_builder import create_rich_fixture_pdf

from rag_assistant.api import RAGApplicationService
from rag_assistant.config import AppSettings
from rag_assistant.domain import AgentResponseStatus, IngestionStatus
from rag_assistant.generation import MockLLMProvider
from rag_assistant.indexing import DeterministicHashEmbedder
from rag_assistant.retrieval import MockLexicalReranker


@pytest.mark.integration
def test_full_rag_lifecycle_and_restart_reload(tmp_path: Path) -> None:
    settings = AppSettings(
        _env_file=None,
        data_dir=tmp_path / "data",
        uploads_dir=tmp_path / "data" / "uploads",
        indexes_dir=tmp_path / "data" / "indexes",
        sessions_dir=tmp_path / "data" / "sessions",
        embedding_provider="mock",
        reranker_provider="mock",
        llm_provider="mock",
        chunk_size_tokens=128,
        chunk_overlap_tokens=16,
    )
    service = RAGApplicationService(
        settings,
        embedder=DeterministicHashEmbedder(dimension=128),
        reranker=MockLexicalReranker(),
        llm=MockLLMProvider(),
    )

    # Empty index asks abstain gracefully.
    empty_resp = service.ask("What was Project Helios uptime?", session_id="s-int")
    assert empty_resp.status == AgentResponseStatus.ABSTAINED

    pdf = create_rich_fixture_pdf(tmp_path / "helios.pdf")
    outcome = service.ingest_pdf_path(pdf)
    assert outcome.record.page_count == 4

    # Uploaded but not yet indexed must report an empty index, not generic abstention.
    unindexed_resp = service.ask("What was Project Helios uptime?", session_id="s-unindexed")
    assert unindexed_resp.status == AgentResponseStatus.ABSTAINED
    assert "empty (0 chunks)" in unindexed_resp.answer

    summary = service.build_or_update_index()
    assert summary.document_count == 1
    assert summary.chunk_count >= 3
    assert service.list_documents()[0].ingestion_status == IngestionStatus.INDEXED

    # Ask direct numeric/table question.
    ans = service.ask(
        "What was Q4 2025 Revenue in the quarterly metrics table?", session_id="s-int"
    )
    assert ans.status == AgentResponseStatus.ANSWERED
    assert ans.citations
    assert ans.citations[0].page_number == 2
    assert "14.8" in ans.citations[0].quoted_support
    assert ans.operational_trace

    # Restart simulation: create fresh service pointing at same directories.
    restarted = RAGApplicationService(
        settings,
        embedder=DeterministicHashEmbedder(dimension=128),
        reranker=MockLexicalReranker(),
        llm=MockLLMProvider(),
    )
    status = restarted.get_status()
    assert status.document_count == 1
    assert status.indexed_chunk_count == summary.chunk_count

    # Second index build with unchanged file must embed 0 chunks.
    noop = restarted.build_or_update_index()
    assert noop.embedded_chunks == 0

    # Delete document must remove it from both registry and active index.
    assert restarted.delete_document(outcome.record.document_id) is True
    assert restarted.get_status().document_count == 0
    assert restarted.get_status().indexed_chunk_count == 0
    after_del = restarted.ask("What was Project Helios uptime?", session_id="s-after")
    assert after_del.status == AgentResponseStatus.ABSTAINED

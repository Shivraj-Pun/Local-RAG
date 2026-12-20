"""Unit tests for Phase 4 hybrid retrieval, RRF fusion, evidence checks, and metrics."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_assistant.domain import (
    CalibrationMetadata,
    ConfigurationError,
    DocumentRecord,
    ExtractedPage,
    IngestionStatus,
    PageDiagnostics,
    ProviderUnavailableError,
)
from rag_assistant.evaluation import (
    context_precision_at_k,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)
from rag_assistant.indexing import Chunker, DeterministicHashEmbedder, IndexStore
from rag_assistant.retrieval import (
    EvidenceAssessor,
    HybridRetriever,
    MockLexicalReranker,
    load_calibration_metadata,
    reciprocal_rank_fusion,
)


class _BrokenReranker:
    model_name = "broken-reranker"
    provider_name = "mock"

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        raise ProviderUnavailableError("simulated outage")


def _build_indexed_store(tmp_path: Path) -> tuple[IndexStore, DeterministicHashEmbedder]:
    embedder = DeterministicHashEmbedder(dimension=128)
    chunker = Chunker(chunk_size_tokens=128, chunk_overlap_tokens=16)
    doc_a = DocumentRecord(
        document_id="doc-a",
        display_name="helios.pdf",
        content_hash="a" * 64,
        mime_type="application/pdf",
        page_count=1,
        ingestion_status=IngestionStatus.EXTRACTED,
    )
    doc_b = DocumentRecord(
        document_id="doc-b",
        display_name="atlas.pdf",
        content_hash="b" * 64,
        mime_type="application/pdf",
        page_count=1,
        ingestion_status=IngestionStatus.EXTRACTED,
    )
    pages_a = [
        ExtractedPage(
            page_number=1,
            text="Project Helios achieved 99.4% uptime and 42 ms average latency in Q4 2025.",
            diagnostics=PageDiagnostics(page_number=1, char_count=72, word_count=13),
        )
    ]
    pages_b = [
        ExtractedPage(
            page_number=1,
            text=(
                "Project Atlas enforces ISO-27001 security controls and zero-trust authentication."
            ),
            diagnostics=PageDiagnostics(page_number=1, char_count=81, word_count=10),
        )
    ]
    store = IndexStore(
        indexes_dir=tmp_path / "indexes",
        embedder=embedder,
        chunk_size_tokens=128,
        chunk_overlap_tokens=16,
        config_fingerprint="fp-ret-test",
    )
    store.upsert_documents(
        document_chunks={
            "doc-a": chunker.chunk_document(doc_a, pages_a),
            "doc-b": chunker.chunk_document(doc_b, pages_b),
        },
        document_hashes={"doc-a": doc_a.content_hash, "doc-b": doc_b.content_hash},
    )
    return store, embedder


@pytest.mark.unit
def test_rrf_handles_empty_duplicates_ties_and_single_modality() -> None:
    assert reciprocal_rank_fusion([], [], top_k=5) == []

    # Duplicates keep their best (first) rank.
    fused = reciprocal_rank_fusion(
        dense_results=[("c1", 0.9), ("c1", 0.5), ("c2", 0.8)],
        sparse_results=[("c2", 2.0), ("c3", 1.0)],
        rrf_k=60,
        top_k=5,
    )
    assert fused[0].chunk_id == "c2"  # rank 2 dense + rank 1 sparse
    assert fused[0].dense_rank == 2
    assert fused[0].sparse_rank == 1
    assert fused[1].chunk_id == "c1"  # rank 1 dense only
    assert fused[1].sparse_rank is None
    assert fused[2].chunk_id == "c3"  # rank 2 sparse only

    # Tie breaking is deterministic by chunk_id.
    tied = reciprocal_rank_fusion([("b", 0.5)], [("a", 0.5)], rrf_k=60, top_k=2)
    assert [x.chunk_id for x in tied] == ["a", "b"]


@pytest.mark.unit
def test_hybrid_retriever_modes_scope_determinism_and_reranker_fallback(tmp_path: Path) -> None:
    store, embedder = _build_indexed_store(tmp_path)
    retriever = HybridRetriever(
        index_store=store,
        embedder=embedder,
        reranker=MockLexicalReranker(),
        final_top_k=2,
    )

    r1 = retriever.retrieve("Helios Q4 uptime latency", mode="hybrid_rerank")
    r2 = retriever.retrieve("Helios Q4 uptime latency", mode="hybrid_rerank")
    assert [r.chunk.chunk_id for r in r1] == [r.chunk.chunk_id for r in r2]
    assert r1[0].chunk.document_id == "doc-a"
    assert r1[0].retrieval_method == "hybrid+rerank"

    scoped = retriever.retrieve("uptime latency", document_scope=["doc-b"], mode="hybrid_rerank")
    assert all(r.chunk.document_id == "doc-b" for r in scoped)

    assert retriever.retrieve("uptime", document_scope=["missing-doc"]) == []
    assert retriever.retrieve("   ") == []

    # Graceful fallback when reranker is unavailable.
    fallback_retriever = HybridRetriever(
        index_store=store,
        embedder=embedder,
        reranker=_BrokenReranker(),
        final_top_k=2,
    )
    fb = fallback_retriever.retrieve("ISO-27001 controls", mode="hybrid_rerank")
    assert fb[0].chunk.document_id == "doc-b"
    assert fb[0].retrieval_method == "hybrid"


@pytest.mark.unit
def test_evidence_assessor_and_calibration_guard(tmp_path: Path) -> None:
    store, embedder = _build_indexed_store(tmp_path)
    retriever = HybridRetriever(
        index_store=store, embedder=embedder, reranker=MockLexicalReranker(), final_top_k=2
    )
    assessor = EvidenceAssessor(min_term_overlap=0.25)

    strong = retriever.retrieve("Helios 99.4% uptime")
    a_strong = assessor.assess("Helios 99.4% uptime", strong, can_retry=True)
    assert a_strong.is_sufficient is True
    assert a_strong.threshold_calibrated is False

    weak = retriever.retrieve("quantum banana telescope recipe")
    a_weak = assessor.assess("quantum banana telescope recipe", weak, can_retry=True)
    assert a_weak.is_sufficient is False
    assert a_weak.should_retry is True
    assert EvidenceAssessor.is_better(a_strong, a_weak) is True

    # Calibration loader rejects mismatched model names.
    cal_path = tmp_path / "cal.json"
    cal = CalibrationMetadata(
        reranker_model="model-v1",
        dataset_hash="abc123",
        sample_count=40,
        threshold=0.5,
    )
    cal_path.write_text(cal.model_dump_json(), encoding="utf-8")
    with pytest.raises(ConfigurationError):
        load_calibration_metadata(cal_path, expected_model="different-model")
    loaded = load_calibration_metadata(cal_path, expected_model="model-v1")
    assert loaded.threshold == 0.5


@pytest.mark.unit
def test_retrieval_metrics_math() -> None:
    retrieved = ["c2", "c1", "c4", "c3"]
    relevant = {"c1", "c3"}
    grades = {"c1": 2.0, "c3": 1.0}

    assert recall_at_k(retrieved, relevant, 2) == pytest.approx(0.5)
    assert recall_at_k(retrieved, relevant, 4) == pytest.approx(1.0)
    assert mrr_at_k(retrieved, relevant, 4) == pytest.approx(0.5)
    assert context_precision_at_k(retrieved, relevant, 4) == pytest.approx(0.5)
    assert 0.0 < ndcg_at_k(retrieved, grades, 4) < 1.0
    assert ndcg_at_k(["c1", "c3"], grades, 2) == pytest.approx(1.0)

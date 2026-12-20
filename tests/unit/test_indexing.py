"""Unit and persistence tests for Phase 3 chunking, tokenization, FAISS, BM25, and IndexStore."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rag_assistant.domain import (
    DocumentRecord,
    ExtractedPage,
    IndexCorruptError,
    IndexIncompatibleError,
    IngestionStatus,
    PageDiagnostics,
)
from rag_assistant.indexing import (
    BM25SparseIndex,
    Chunker,
    DeterministicHashEmbedder,
    FaissVectorStore,
    IndexStore,
    tokenize_technical,
)


def _make_doc(doc_id: str, content_hash: str, name: str = "report.pdf") -> DocumentRecord:
    return DocumentRecord(
        document_id=doc_id,
        display_name=name,
        content_hash=content_hash,
        mime_type="application/pdf",
        page_count=2,
        ingestion_status=IngestionStatus.EXTRACTED,
    )


def _make_pages(texts: list[str]) -> list[ExtractedPage]:
    pages: list[ExtractedPage] = []
    for idx, text in enumerate(texts, start=1):
        pages.append(
            ExtractedPage(
                page_number=idx,
                text=text,
                headings=["SECTION 1"],
                diagnostics=PageDiagnostics(
                    page_number=idx,
                    char_count=len(text),
                    word_count=len(text.split()),
                ),
            )
        )
    return pages


@pytest.mark.unit
def test_tokenize_technical_preserves_identifiers_and_numbers() -> None:
    tokens = tokenize_technical("ISO-27001 achieved 99.4% uptime with Q4-2025 BM25/RRF.")
    assert "iso-27001" in tokens
    assert "iso" in tokens
    assert "27001" in tokens
    assert "99.4%" in tokens
    assert "q4-2025" in tokens
    assert "bm25/rrf" in tokens
    assert "bm25" in tokens
    assert "rrf" in tokens


@pytest.mark.unit
def test_chunker_preserves_page_numbers_table_rows_and_stable_ids() -> None:
    doc = _make_doc("doc-alpha", "a" * 64)
    pages = _make_pages(
        [
            "Paragraph one about latency.\n\nMetric | Q3 | Q4\nLatency | 50ms | 42ms\n",
            "Second page discusses security controls and prompt injection defenses.",
        ]
    )
    chunker = Chunker(chunk_size_tokens=64, chunk_overlap_tokens=16, approx_chars_per_token=4)
    chunks_a = chunker.chunk_document(doc, pages)
    chunks_b = chunker.chunk_document(doc, pages)

    assert [c.chunk_id for c in chunks_a] == [c.chunk_id for c in chunks_b]
    assert chunks_a[0].page_number == 1
    assert chunks_a[-1].page_number == 2
    assert any("Metric | Q3 | Q4" in c.text and "Latency | 50ms | 42ms" in c.text for c in chunks_a)


@pytest.mark.unit
def test_faiss_and_bm25_handle_empty_and_mismatched_inputs() -> None:
    empty_dense = FaissVectorStore()
    assert empty_dense.search(np.ones(16, dtype=np.float32), top_k=5) == []

    dense = FaissVectorStore(dimension=4)
    with pytest.raises(IndexIncompatibleError):
        dense.add(np.array([[1.0, 2.0]], dtype=np.float32), ["c1"])
    with pytest.raises(IndexIncompatibleError):
        dense.add(np.array([[np.nan, 0.0, 0.0, 0.0]], dtype=np.float32), ["c1"])

    empty_bm25 = BM25SparseIndex()
    empty_bm25.build([])
    assert empty_bm25.search("anything", top_k=5) == []


@pytest.mark.integration
def test_index_store_atomic_persist_reload_reuse_and_delete(tmp_path: Path) -> None:
    embedder = DeterministicHashEmbedder(dimension=128)
    chunker = Chunker(chunk_size_tokens=128, chunk_overlap_tokens=16)

    doc1 = _make_doc("doc-1", "1" * 64, "helios.pdf")
    chunks1 = chunker.chunk_document(
        doc1,
        _make_pages(["Project Helios latency averaged 42 ms in Q4 2025.", "Uptime was 99.4%."]),
    )
    doc2 = _make_doc("doc-2", "2" * 64, "atlas.pdf")
    chunks2 = chunker.chunk_document(
        doc2,
        _make_pages(["Project Atlas uses ISO-27001 controls for security compliance."]),
    )

    store = IndexStore(
        indexes_dir=tmp_path / "indexes",
        embedder=embedder,
        chunk_size_tokens=128,
        chunk_overlap_tokens=16,
        config_fingerprint="fp-v1-0001",
    )
    s1 = store.upsert_documents(
        document_chunks={"doc-1": chunks1},
        document_hashes={"doc-1": doc1.content_hash},
    )
    assert s1.embedded_chunks == len(chunks1)
    assert s1.reused_chunks == 0

    # Reload in a fresh IndexStore instance and verify equivalence.
    reloaded = IndexStore(
        indexes_dir=tmp_path / "indexes",
        embedder=embedder,
        chunk_size_tokens=128,
        chunk_overlap_tokens=16,
        config_fingerprint="fp-v1-0001",
    )
    assert reloaded.load() is True
    assert reloaded.chunk_count == len(chunks1)
    qvec = embedder.embed_query("Helios latency Q4 2025")
    assert reloaded.dense_store.search(qvec, top_k=2) == store.dense_store.search(qvec, top_k=2)

    # Adding doc-2 must reuse all unchanged doc-1 embeddings.
    s2 = reloaded.upsert_documents(
        document_chunks={"doc-2": chunks2},
        document_hashes={"doc-2": doc2.content_hash},
    )
    assert s2.reused_chunks == len(chunks1)
    assert s2.embedded_chunks == len(chunks2)
    assert s2.document_count == 2

    # Deleting doc-1 must remove its chunks and vectors cleanly.
    s3 = reloaded.delete_documents(["doc-1"])
    assert s3.document_count == 1
    assert s3.chunk_count == len(chunks2)
    assert reloaded.allowed_chunk_ids_for_documents(["doc-1"]) == set()


@pytest.mark.unit
def test_index_store_detects_incompatible_and_corrupt_manifests(tmp_path: Path) -> None:
    embedder = DeterministicHashEmbedder(dimension=64)
    doc = _make_doc("doc-1", "1" * 64)
    chunks = Chunker(chunk_size_tokens=64, chunk_overlap_tokens=8).chunk_document(
        doc, _make_pages(["Sample indexed text for compatibility test."])
    )
    store = IndexStore(
        indexes_dir=tmp_path / "indexes",
        embedder=embedder,
        chunk_size_tokens=64,
        chunk_overlap_tokens=8,
        config_fingerprint="fp-original",
    )
    store.upsert_documents(
        document_chunks={"doc-1": chunks}, document_hashes={"doc-1": doc.content_hash}
    )

    mismatch = IndexStore(
        indexes_dir=tmp_path / "indexes",
        embedder=embedder,
        chunk_size_tokens=128,
        chunk_overlap_tokens=16,
        config_fingerprint="fp-changed",
    )
    with pytest.raises(IndexIncompatibleError):
        mismatch.load(require_compatible=True)

    # Corrupt manifest.json and verify IndexCorruptError.
    manifest_path = tmp_path / "indexes" / "active" / "manifest.json"
    manifest_path.write_text("{not-valid-json", encoding="utf-8")
    with pytest.raises(IndexCorruptError):
        store.load(require_compatible=True)

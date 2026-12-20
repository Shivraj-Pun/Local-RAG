"""Unit tests for Phase 2 PDF ingestion, normalization, scanning detection, and dedup."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.fixtures.pdf_builder import (
    create_encrypted_pdf,
    create_rich_fixture_pdf,
    create_scanned_pdf,
    create_text_pdf,
)

from rag_assistant.domain import (
    EncryptedDocumentError,
    FileLimitExceededError,
    IngestionStatus,
    UnsupportedFileError,
)
from rag_assistant.ingestion import (
    IngestionService,
    PyMuPDFExtractor,
    detect_table_like_content,
    extract_headings,
    normalize_page_text,
)


class _FakeOCR:
    def __init__(self, text: str) -> None:
        self._text = text
        self.calls: list[int] = []

    def extract_page_text(self, pdf_path: Path, page_number: int) -> str:
        self.calls.append(page_number)
        return self._text


@pytest.mark.unit
def test_normalize_page_text_preserves_tables_and_rejoins_hyphenated_words() -> None:
    raw = (
        "1. RESULTS\r\n"
        "The retrieval pipe-\nline achieved   98.5% recall.\n\n\n"
        "Metric   |   Q3   |   Q4\n"
        "Recall   |   0.81 |   0.89\n"
    )
    norm = normalize_page_text(raw)
    assert "pipeline" in norm
    assert "98.5% recall." in norm
    assert "Metric   |   Q3   |   Q4" in norm
    assert "\n\n\n" not in norm
    assert detect_table_like_content(norm) is True
    assert "1. RESULTS" in extract_headings(norm)


@pytest.mark.unit
def test_ingest_rich_pdf_preserves_page_numbers_and_flags_blank(tmp_path: Path) -> None:
    pdf_path = create_rich_fixture_pdf(tmp_path / "helios_report.pdf")
    service = IngestionService(
        uploads_dir=tmp_path / "uploads",
        extractor=PyMuPDFExtractor(),
    )
    outcome = service.ingest_path(pdf_path)

    assert outcome.is_duplicate is False
    assert outcome.record.page_count == 4
    assert outcome.record.ingestion_status == IngestionStatus.EXTRACTED
    assert outcome.record.blank_pages == [3]
    assert [p.page_number for p in outcome.pages] == [1, 2, 3, 4]
    assert "99.4%" in outcome.pages[0].text
    assert outcome.pages[1].diagnostics.has_table_like_content is True
    assert outcome.pages[2].diagnostics.is_blank is True


@pytest.mark.unit
def test_reingesting_identical_pdf_returns_duplicate_without_new_record(tmp_path: Path) -> None:
    pdf_path = create_text_pdf(tmp_path / "doc.pdf", ["Hello RAG world."])
    service = IngestionService(
        uploads_dir=tmp_path / "uploads",
        extractor=PyMuPDFExtractor(),
    )
    first = service.ingest_path(pdf_path)
    second = service.ingest_bytes(pdf_path.read_bytes(), "renamed_copy.pdf")

    assert first.is_duplicate is False
    assert second.is_duplicate is True
    assert second.record.ingestion_status == IngestionStatus.DUPLICATE
    assert second.record.document_id == first.record.document_id
    assert len(service.list_documents()) == 1


@pytest.mark.unit
def test_scanned_pdf_reports_ocr_needed_or_invokes_ocr_provider(tmp_path: Path) -> None:
    pdf_path = create_scanned_pdf(tmp_path / "scan.pdf")

    no_ocr = IngestionService(
        uploads_dir=tmp_path / "uploads_no_ocr",
        extractor=PyMuPDFExtractor(ocr_provider=None),
    )
    res_no_ocr = no_ocr.ingest_path(pdf_path)
    assert res_no_ocr.record.ingestion_status == IngestionStatus.PARTIAL_OCR_NEEDED
    assert res_no_ocr.record.scanned_pages == [1]

    fake_ocr = _FakeOCR("Scanned invoice total: 450 USD.")
    with_ocr = IngestionService(
        uploads_dir=tmp_path / "uploads_ocr",
        extractor=PyMuPDFExtractor(ocr_provider=fake_ocr),
    )
    res_with_ocr = with_ocr.ingest_path(pdf_path)
    assert fake_ocr.calls == [1]
    assert res_with_ocr.record.ingestion_status == IngestionStatus.EXTRACTED
    assert "450 USD" in res_with_ocr.pages[0].text
    assert res_with_ocr.pages[0].diagnostics.ocr_applied is True


@pytest.mark.unit
def test_encrypted_and_malformed_and_oversized_pdfs_fail_safely(tmp_path: Path) -> None:
    enc_path = create_encrypted_pdf(tmp_path / "locked.pdf")
    service = IngestionService(
        uploads_dir=tmp_path / "uploads",
        extractor=PyMuPDFExtractor(max_pages=2),
    )
    with pytest.raises(EncryptedDocumentError):
        service.ingest_path(enc_path)

    with pytest.raises(UnsupportedFileError):
        service.ingest_bytes(b"%PDF-1.7\ncorrupted binary junk", "corrupt.pdf")

    three_page = create_text_pdf(tmp_path / "three.pdf", ["p1", "p2", "p3"])
    with pytest.raises(FileLimitExceededError):
        service.ingest_path(three_page)

    tiny_service = IngestionService(
        uploads_dir=tmp_path / "uploads_tiny",
        extractor=PyMuPDFExtractor(),
        max_upload_bytes=128,
    )
    with pytest.raises(FileLimitExceededError):
        tiny_service.ingest_path(three_page)

    # Failed uploads must not leave stray records.
    assert service.list_documents() == []

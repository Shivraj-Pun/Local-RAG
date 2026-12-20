"""Security tests for upload validation, path traversal, and filename sanitization."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.fixtures.pdf_builder import create_text_pdf

from rag_assistant.domain import UnsupportedFileError, ValidationError
from rag_assistant.ingestion import (
    IngestionService,
    PyMuPDFExtractor,
    safe_resolve_under,
    sanitize_display_filename,
)


@pytest.mark.security
def test_sanitize_display_filename_strips_traversal_and_control_chars() -> None:
    assert sanitize_display_filename("../../etc/passwd.pdf") == "passwd.pdf"
    assert sanitize_display_filename("C:\\Windows\\System32\\evil.pdf") == "evil.pdf"
    assert sanitize_display_filename("bad\x00name.pdf") == "document.pdf"
    assert sanitize_display_filename("..") == "document.pdf"


@pytest.mark.security
def test_safe_resolve_under_blocks_traversal_keys(tmp_path: Path) -> None:
    base = tmp_path / "uploads"
    base.mkdir()
    for malicious in ("../secret.pdf", "sub/file.pdf", "a\\b.pdf", "bad\x00.pdf", ""):
        with pytest.raises(ValidationError):
            safe_resolve_under(base, malicious)


@pytest.mark.security
def test_non_pdf_magic_bytes_and_extension_spoofing_rejected(tmp_path: Path) -> None:
    service = IngestionService(uploads_dir=tmp_path / "uploads", extractor=PyMuPDFExtractor())
    with pytest.raises(UnsupportedFileError):
        service.ingest_bytes(b"#!/bin/sh\nrm -rf /", "script.pdf")
    with pytest.raises(UnsupportedFileError):
        service.ingest_bytes(b"%PDF-1.7\nfake", "malware.exe")
    with pytest.raises(UnsupportedFileError):
        service.ingest_bytes(b"%PDF-1.7\nfake", "doc.pdf", declared_mime="text/html")


@pytest.mark.security
def test_malicious_filename_never_used_as_storage_path(tmp_path: Path) -> None:
    pdf_path = create_text_pdf(tmp_path / "benign.pdf", ["Safe text"])
    service = IngestionService(uploads_dir=tmp_path / "uploads", extractor=PyMuPDFExtractor())
    outcome = service.ingest_bytes(pdf_path.read_bytes(), "../../escape\\attempt.pdf")
    assert outcome.record.storage_key is not None
    assert ".." not in outcome.record.storage_key
    assert "/" not in outcome.record.storage_key
    assert "\\" not in outcome.record.storage_key
    stored = service.get_document_path(outcome.record.document_id)
    assert stored is not None
    assert stored.resolve().parent == (tmp_path / "uploads").resolve()

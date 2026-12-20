"""Unit tests for optional TesseractOCRProvider."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_assistant.domain import ProviderUnavailableError
from rag_assistant.ingestion import TesseractOCRProvider


@pytest.mark.unit
def test_tesseract_provider_reports_unavailable_when_binary_missing(tmp_path: Path) -> None:
    missing_bin = tmp_path / "nonexistent_tesseract.exe"
    provider = TesseractOCRProvider(tesseract_cmd=missing_bin)
    assert provider.is_available() is False
    with pytest.raises(ProviderUnavailableError):
        provider.extract_page_text(tmp_path / "dummy.pdf", 1)

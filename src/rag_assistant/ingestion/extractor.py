"""PDF extraction adapter built on PyMuPDF (fitz) with optional OCR hook."""

from __future__ import annotations

import time
from pathlib import Path

from rag_assistant.domain.errors import (
    EncryptedDocumentError,
    FileLimitExceededError,
    IngestionError,
    UnsupportedFileError,
)
from rag_assistant.domain.models import ExtractedPage, PageDiagnostics
from rag_assistant.domain.protocols import OCRProvider
from rag_assistant.ingestion.normalization import (
    detect_table_like_content,
    extract_headings,
    normalize_page_text,
)


class PyMuPDFExtractor:
    """Page-level PDF extractor with encryption, page-limit, timeout, and scan detection."""

    def __init__(
        self,
        *,
        max_pages: int = 200,
        max_extraction_seconds: int = 60,
        min_text_chars_per_page: int = 20,
        ocr_provider: OCRProvider | None = None,
    ) -> None:
        self._max_pages = max_pages
        self._max_extraction_seconds = max_extraction_seconds
        self._min_text_chars_per_page = min_text_chars_per_page
        self._ocr_provider = ocr_provider

    @property
    def supported_mime_types(self) -> frozenset[str]:
        return frozenset({"application/pdf", "application/x-pdf"})

    def extract(self, file_path: Path) -> list[ExtractedPage]:
        try:
            import pymupdf
        except ImportError as exc:
            raise IngestionError(
                "PyMuPDF (pymupdf) is not installed.",
                safe_message="PDF extraction library PyMuPDF is not installed.",
            ) from exc

        started = time.perf_counter()
        try:
            # Open from bytes so Windows never holds a dangling file handle on corrupt PDFs.
            raw_bytes = file_path.read_bytes()
            doc = pymupdf.open(stream=raw_bytes, filetype="pdf")  # type: ignore[no-untyped-call]
        except Exception as exc:
            raise UnsupportedFileError(
                f"Failed to open PDF: {exc}",
                safe_message="The uploaded PDF is corrupted or unreadable.",
            ) from exc

        try:
            if doc.is_encrypted:
                raise EncryptedDocumentError(
                    "Encrypted PDFs are not supported without explicit decryption.",
                    safe_message="Encrypted or password-protected PDFs are not supported.",
                )

            page_count = int(doc.page_count)
            if page_count <= 0:
                raise IngestionError(
                    "PDF contains zero pages.",
                    safe_message="The uploaded PDF contains no pages.",
                )
            if page_count > self._max_pages:
                raise FileLimitExceededError(
                    f"PDF has {page_count} pages, exceeding limit {self._max_pages}.",
                    safe_message=(
                        f"PDF has {page_count} pages, exceeding the limit of "
                        f"{self._max_pages} pages."
                    ),
                    details={"page_count": page_count, "max_pages": self._max_pages},
                )

            pages: list[ExtractedPage] = []
            for idx in range(page_count):
                if (time.perf_counter() - started) > self._max_extraction_seconds:
                    raise FileLimitExceededError(
                        f"PDF extraction exceeded {self._max_extraction_seconds}s timeout.",
                        safe_message="PDF extraction timed out.",
                    )
                page_number = idx + 1
                page = doc.load_page(idx)  # type: ignore[no-untyped-call]
                raw_text = page.get_text("text", sort=True) or ""
                normalized = normalize_page_text(raw_text)
                images = page.get_images(full=False) or []
                has_images = len(images) > 0
                char_count = len(normalized)
                is_blank = char_count == 0 and not has_images
                is_scanned_candidate = has_images and char_count < self._min_text_chars_per_page
                ocr_applied = False
                warnings: list[str] = []

                if is_scanned_candidate and self._ocr_provider is not None:
                    try:
                        ocr_text = self._ocr_provider.extract_page_text(file_path, page_number)
                        ocr_normalized = normalize_page_text(ocr_text)
                        if len(ocr_normalized) > char_count:
                            normalized = ocr_normalized
                            char_count = len(normalized)
                            ocr_applied = True
                    except Exception as ocr_exc:
                        warnings.append(f"ocr_failed: {type(ocr_exc).__name__}")
                elif is_scanned_candidate:
                    warnings.append("ocr_required")
                elif is_blank:
                    warnings.append("blank_page")

                word_count = len(normalized.split()) if normalized else 0
                pages.append(
                    ExtractedPage(
                        page_number=page_number,
                        text=normalized,
                        headings=extract_headings(normalized),
                        diagnostics=PageDiagnostics(
                            page_number=page_number,
                            char_count=char_count,
                            word_count=word_count,
                            is_blank=is_blank,
                            is_scanned_candidate=is_scanned_candidate,
                            ocr_applied=ocr_applied,
                            has_table_like_content=detect_table_like_content(normalized),
                            warnings=warnings,
                        ),
                    )
                )
            return pages
        finally:
            doc.close()  # type: ignore[no-untyped-call]

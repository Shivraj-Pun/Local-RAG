"""Document ingestion: validation, normalization, extraction, and deduplication."""

from rag_assistant.ingestion.extractor import PyMuPDFExtractor
from rag_assistant.ingestion.normalization import (
    detect_table_like_content,
    extract_headings,
    normalize_page_text,
)
from rag_assistant.ingestion.ocr import TesseractOCRProvider, find_tesseract_executable
from rag_assistant.ingestion.service import IngestionOutcome, IngestionService
from rag_assistant.ingestion.validation import (
    safe_resolve_under,
    sanitize_display_filename,
    validate_pdf_bytes,
)

__all__ = [
    "IngestionOutcome",
    "IngestionService",
    "PyMuPDFExtractor",
    "TesseractOCRProvider",
    "detect_table_like_content",
    "extract_headings",
    "find_tesseract_executable",
    "normalize_page_text",
    "safe_resolve_under",
    "sanitize_display_filename",
    "validate_pdf_bytes",
]

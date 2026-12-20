"""Structured application errors with safe user-facing messages."""

from __future__ import annotations

from typing import Any


class RAGError(Exception):
    """Base exception for all expected application errors."""

    error_code: str = "rag_error"

    def __init__(
        self,
        message: str,
        *,
        safe_message: str | None = None,
        details: dict[str, Any] | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.safe_message = safe_message or message
        self.details: dict[str, Any] = details or {}
        self.retryable = retryable

    def to_safe_dict(self) -> dict[str, Any]:
        """Return a redacted representation safe for UI or structured logs."""
        return {
            "error_code": self.error_code,
            "message": self.safe_message,
            "retryable": self.retryable,
        }


class ConfigurationError(RAGError):
    error_code = "configuration_error"


class ValidationError(RAGError):
    error_code = "validation_error"


class IngestionError(RAGError):
    error_code = "ingestion_error"


class UnsupportedFileError(IngestionError):
    error_code = "unsupported_file"


class FileLimitExceededError(IngestionError):
    error_code = "file_limit_exceeded"


class EncryptedDocumentError(IngestionError):
    error_code = "encrypted_document"


class DuplicateDocumentError(IngestionError):
    error_code = "duplicate_document"


class IndexError_(RAGError):  # noqa: N818
    """Indexing/persistence error (named with trailing underscore to avoid shadowing builtin)."""

    error_code = "index_error"


class IndexCorruptError(IndexError_):
    error_code = "index_corrupt"


class IndexIncompatibleError(IndexError_):
    error_code = "index_incompatible"


class RetrievalError(RAGError):
    error_code = "retrieval_error"


class ProviderUnavailableError(RAGError):
    error_code = "provider_unavailable"

    def __init__(
        self,
        message: str,
        *,
        safe_message: str | None = None,
        details: dict[str, Any] | None = None,
        retryable: bool = True,
    ) -> None:
        super().__init__(
            message,
            safe_message=safe_message,
            details=details,
            retryable=retryable,
        )


class GenerationError(RAGError):
    error_code = "generation_error"


class StructuredOutputError(GenerationError):
    error_code = "structured_output_error"


class CitationValidationError(GenerationError):
    error_code = "citation_validation_error"


class SessionError(RAGError):
    error_code = "session_error"

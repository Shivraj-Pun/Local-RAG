"""Explicit Pydantic domain contracts shared across all application boundaries."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class IngestionStatus(StrEnum):
    PENDING = "pending"
    EXTRACTED = "extracted"
    PARTIAL_OCR_NEEDED = "partial_ocr_needed"
    INDEXED = "indexed"
    DUPLICATE = "duplicate"
    FAILED = "failed"


class RouteAction(StrEnum):
    CHAT = "chat"
    CLARIFY = "clarify"
    SEARCH = "search"


class AgentResponseStatus(StrEnum):
    ANSWERED = "answered"
    CHAT = "chat"
    CLARIFICATION_REQUIRED = "clarification_required"
    ABSTAINED = "abstained"
    ERROR = "error"


class PageDiagnostics(BaseModel):
    """Per-page extraction diagnostics stored alongside ingestion output."""

    model_config = ConfigDict(extra="forbid")

    page_number: int = Field(ge=1)
    char_count: int = Field(ge=0)
    word_count: int = Field(ge=0)
    is_blank: bool = False
    is_scanned_candidate: bool = False
    ocr_applied: bool = False
    has_table_like_content: bool = False
    warnings: list[str] = Field(default_factory=list)


class ExtractedPage(BaseModel):
    """Normalized text extracted from a single document page."""

    model_config = ConfigDict(extra="forbid")

    page_number: int = Field(ge=1)
    text: str
    headings: list[str] = Field(default_factory=list)
    diagnostics: PageDiagnostics


class DocumentRecord(BaseModel):
    """Canonical metadata record for an ingested document."""

    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=1, max_length=128)
    display_name: str = Field(min_length=1, max_length=255)
    content_hash: str = Field(min_length=16, max_length=128)
    mime_type: str = Field(min_length=1, max_length=128)
    page_count: int = Field(ge=0)
    ingestion_status: IngestionStatus
    created_at: datetime = Field(default_factory=utc_now)
    storage_key: str | None = None
    size_bytes: int = Field(default=0, ge=0)
    scanned_pages: list[int] = Field(default_factory=list)
    blank_pages: list[int] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error_message: str | None = None

    @field_validator("display_name")
    @classmethod
    def sanitize_display_name(cls, value: str) -> str:
        # Strip path separators and control characters so filenames cannot spoof paths or UI.
        cleaned = "".join(ch for ch in value if ch.isprintable())
        cleaned = cleaned.replace("/", "_").replace("\\", "_").strip()
        if not cleaned:
            return "document"
        return cleaned[:255]


class ChunkRecord(BaseModel):
    """Single indexed chunk preserving document and page provenance."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(min_length=1, max_length=160)
    document_id: str = Field(min_length=1, max_length=128)
    page_number: int | None = Field(default=None, ge=1)
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)
    token_count: int = Field(ge=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    """Retrieved chunk together with per-stage ranks and scores."""

    model_config = ConfigDict(extra="forbid")

    chunk: ChunkRecord
    dense_rank: int | None = Field(default=None, ge=1)
    dense_score: float | None = None
    sparse_rank: int | None = Field(default=None, ge=1)
    sparse_score: float | None = None
    fused_score: float | None = None
    reranker_score: float | None = None
    retrieval_method: str = Field(default="hybrid", min_length=1, max_length=64)


class SourceCitation(BaseModel):
    """Application-owned citation mapped strictly from validated retrieved chunks."""

    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(min_length=1, max_length=32)
    document_id: str = Field(min_length=1, max_length=128)
    display_name: str = Field(min_length=1, max_length=255)
    page_number: int | None = Field(default=None, ge=1)
    chunk_id: str = Field(min_length=1, max_length=160)
    quoted_support: str = Field(default="", max_length=500)


class TraceEvent(BaseModel):
    """Operational trace event; must never contain hidden reasoning or full document text."""

    model_config = ConfigDict(extra="forbid")

    event_name: str = Field(min_length=1, max_length=100)
    timestamp: datetime = Field(default_factory=utc_now)
    duration_ms: float = Field(default=0.0, ge=0.0)
    safe_attributes: dict[str, str | int | float | bool | list[str] | None] = Field(
        default_factory=dict
    )


class ConversationMessage(BaseModel):
    """Clean role/content turn stored in bounded session history."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)
    created_at: datetime = Field(default_factory=utc_now)
    document_scope: list[str] | None = None


class RouteDecision(BaseModel):
    """Validated router output."""

    model_config = ConfigDict(extra="forbid")

    action: RouteAction
    rewritten_query: str | None = Field(default=None, max_length=500)
    clarification_question: str | None = Field(default=None, max_length=400)
    reason_category: str = Field(default="model_routed", max_length=80)
    is_overview: bool = False


class GroundedAnswerDraft(BaseModel):
    """Strict schema expected from the generation LLM (references source IDs only)."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(min_length=1, max_length=8000)
    source_ids: list[str] = Field(default_factory=list, max_length=20)
    follow_ups: list[str] = Field(default_factory=list, max_length=5)
    abstained: bool = False
    conflict_noted: bool = False
    quotes: dict[str, str] = Field(default_factory=dict)


class EvidenceAssessment(BaseModel):
    """Outcome of evaluating whether retrieved evidence is sufficient."""

    model_config = ConfigDict(extra="forbid")

    is_sufficient: bool
    should_retry: bool
    reason_category: str = Field(min_length=1, max_length=80)
    quality_score: float = 0.0
    threshold_calibrated: bool = False
    term_overlap: float = Field(default=0.0, ge=0.0, le=1.0)
    candidate_count: int = Field(default=0, ge=0)
    top_reranker_score: float | None = None
    top_dense_score: float | None = None
    top_sparse_score: float | None = None


class AgentResponse(BaseModel):
    """Top-level response returned by the conversational RAG orchestrator."""

    model_config = ConfigDict(extra="forbid")

    answer: str
    citations: list[SourceCitation] = Field(default_factory=list)
    follow_ups: list[str] = Field(default_factory=list, max_length=3)
    status: AgentResponseStatus
    clarification_question: str | None = None
    operational_trace: list[TraceEvent] = Field(default_factory=list)
    latency_ms: float = Field(default=0.0, ge=0.0)
    session_id: str | None = None
    warnings: list[str] = Field(default_factory=list)
    error_code: str | None = None


class IndexManifest(BaseModel):
    """Versioned manifest persisted alongside dense/sparse indexes."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0.0"
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    embedding_provider: str
    embedding_model: str
    embedding_dim: int = Field(ge=1)
    embedding_normalized: bool = True
    chunk_size_tokens: int = Field(ge=16)
    chunk_overlap_tokens: int = Field(ge=0)
    tokenizer_version: str = "tech-v1"
    document_count: int = Field(ge=0)
    chunk_count: int = Field(ge=0)
    document_hashes: dict[str, str] = Field(default_factory=dict)
    config_fingerprint: str = Field(min_length=8, max_length=128)


class CalibrationMetadata(BaseModel):
    """Provenance record required before using any reranker threshold."""

    model_config = ConfigDict(extra="forbid")

    reranker_model: str
    model_version: str = "unspecified"
    dataset_hash: str
    sample_count: int = Field(ge=1)
    threshold: float
    target_metric: str = "f1"
    precision_at_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    recall_at_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    created_at: datetime = Field(default_factory=utc_now)
    notes: str = ""

"""Typed application settings loaded from environment variables and `.env`."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic import ValidationError as PydanticValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from rag_assistant.domain.errors import ConfigurationError

ComputeDevice = Literal["auto", "cpu", "cuda", "mps"]
EmbeddingProviderName = Literal["sentence_transformers", "mock"]
RerankerProviderName = Literal["cross_encoder", "mock", "none"]
LLMProviderName = Literal["ollama", "mock"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]


class AppSettings(BaseSettings):
    """Central validated configuration for the Local-RAG application."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_env: Literal["development", "test", "production"] = "development"
    app_name: str = "Intelligent Knowledge Retrieval & RAG Assistant"

    # Storage paths
    data_dir: Path = Path("data")
    uploads_dir: Path = Path("data/uploads")
    indexes_dir: Path = Path("data/indexes")
    sessions_dir: Path = Path("data/sessions")

    # Hardware / compute (defaults to CPU to avoid unapproved GPU use)
    compute_device: ComputeDevice = "cpu"

    # Ingestion limits
    max_upload_size_mb: int = Field(default=25, ge=1, le=200)
    max_pdf_pages: int = Field(default=200, ge=1, le=2000)
    max_extraction_seconds: int = Field(default=60, ge=5, le=600)
    min_text_chars_per_page: int = Field(default=20, ge=0, le=500)
    enable_ocr: bool = False

    # Chunking
    chunk_size_tokens: int = Field(default=512, ge=32, le=4096)
    chunk_overlap_tokens: int = Field(default=64, ge=0, le=1024)
    approx_chars_per_token: int = Field(default=4, ge=2, le=8)
    tokenizer_version: str = "tech-v1"

    # Embedding model
    embedding_provider: EmbeddingProviderName = "sentence_transformers"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embedding_batch_size: int = Field(default=16, ge=1, le=256)
    embedding_normalize: bool = True

    # Reranker model
    reranker_enabled: bool = True
    reranker_provider: RerankerProviderName = "cross_encoder"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_batch_size: int = Field(default=16, ge=1, le=128)

    # Retrieval
    dense_top_k: int = Field(default=20, ge=1, le=200)
    sparse_top_k: int = Field(default=20, ge=1, le=200)
    rrf_k: int = Field(default=60, ge=1, le=1000)
    rerank_top_k: int = Field(default=20, ge=1, le=100)
    final_top_k: int = Field(default=5, ge=1, le=30)
    max_context_tokens: int = Field(default=3000, ge=256, le=32000)

    # Adaptive recovery & evidence assessment
    max_query_retries: int = Field(default=1, ge=0, le=2)
    calibrated_reranker_threshold: float | None = None
    calibration_metadata_path: Path | None = None
    min_evidence_term_overlap: float = Field(default=0.35, ge=0.0, le=1.0)

    # LLM generation
    llm_provider: LLMProviderName = "ollama"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:3b"
    llm_timeout_seconds: float = Field(default=120.0, ge=1.0, le=300.0)
    llm_max_retries: int = Field(default=1, ge=0, le=3)
    llm_temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    llm_max_tokens: int = Field(default=1024, ge=64, le=8192)
    max_follow_ups: int = Field(default=3, ge=0, le=3)

    # Sessions
    session_max_turns: int = Field(default=10, ge=1, le=100)
    session_max_history_tokens: int = Field(default=2000, ge=100, le=16000)
    persist_sessions: bool = False

    # Observability & privacy
    log_level: LogLevel = "INFO"
    log_redact_content: bool = True
    trace_include_rewritten_query: bool = False
    trace_include_excerpts: bool = True

    @field_validator("ollama_base_url")
    @classmethod
    def validate_ollama_url(cls, value: str) -> str:
        stripped = value.strip().rstrip("/")
        if not (stripped.startswith("http://") or stripped.startswith("https://")):
            raise ValueError("OLLAMA_BASE_URL must start with http:// or https://")
        return stripped

    @model_validator(mode="after")
    def validate_relationships(self) -> AppSettings:
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError("chunk_overlap_tokens must be strictly less than chunk_size_tokens")
        if self.final_top_k > self.rerank_top_k:
            raise ValueError("final_top_k cannot exceed rerank_top_k")
        if (
            self.calibrated_reranker_threshold is not None
            and self.calibration_metadata_path is None
        ):
            raise ValueError(
                "calibrated_reranker_threshold requires calibration_metadata_path "
                "to prove model-specific calibration (AGENTS.md rule 7)"
            )
        return self

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    def index_config_fingerprint(self) -> str:
        """Stable SHA-256 fingerprint for index compatibility checks."""
        payload = {
            "schema_version": "1.0.0",
            "embedding_provider": self.embedding_provider,
            "embedding_model": self.embedding_model,
            "embedding_normalize": self.embedding_normalize,
            "chunk_size_tokens": self.chunk_size_tokens,
            "chunk_overlap_tokens": self.chunk_overlap_tokens,
            "approx_chars_per_token": self.approx_chars_per_token,
            "tokenizer_version": self.tokenizer_version,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]

    def ensure_directories(self) -> None:
        """Create configured local data directories safely."""
        for directory in (self.data_dir, self.uploads_dir, self.indexes_dir, self.sessions_dir):
            directory.mkdir(parents=True, exist_ok=True)


def load_settings(**overrides: object) -> AppSettings:
    """Load and validate settings, raising ConfigurationError with actionable guidance."""
    try:
        return AppSettings(**overrides)  # type: ignore[arg-type]
    except PydanticValidationError as exc:
        raise ConfigurationError(
            f"Invalid application configuration: {exc}",
            safe_message="Application configuration is invalid. Check .env or settings values.",
            details={"errors": exc.errors()},
        ) from exc

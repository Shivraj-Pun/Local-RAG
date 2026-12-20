"""Dependency-injection Protocols for swappable providers and storage backends."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from rag_assistant.domain.models import ChunkRecord, ExtractedPage


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Produces dense float32 embeddings for documents and queries."""

    @property
    def model_name(self) -> str: ...

    @property
    def provider_name(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    def embed_texts(self, texts: Sequence[str]) -> NDArray[np.float32]: ...

    def embed_query(self, query: str) -> NDArray[np.float32]: ...


@runtime_checkable
class RerankerProvider(Protocol):
    """Scores (query, passage) pairs; higher scores indicate stronger relevance."""

    @property
    def model_name(self) -> str: ...

    @property
    def provider_name(self) -> str: ...

    def score_pairs(self, query: str, passages: Sequence[str]) -> list[float]: ...


@runtime_checkable
class LLMProvider(Protocol):
    """Text/JSON generation adapter (e.g., local Ollama or deterministic mock)."""

    @property
    def model_name(self) -> str: ...

    @property
    def provider_name(self) -> str: ...

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> str: ...

    def is_available(self) -> bool: ...


@runtime_checkable
class OCRProvider(Protocol):
    """Optional OCR adapter for scanned/image-only PDF pages."""

    def extract_page_text(self, pdf_path: Path, page_number: int) -> str: ...


@runtime_checkable
class DocumentExtractor(Protocol):
    """Extensible extractor interface for PDF (and future DOCX/TXT) documents."""

    @property
    def supported_mime_types(self) -> frozenset[str]: ...

    def extract(self, file_path: Path) -> list[ExtractedPage]: ...


@runtime_checkable
class VectorStore(Protocol):
    """Dense vector store abstraction (FAISS locally; swappable later)."""

    @property
    def size(self) -> int: ...

    @property
    def dimension(self) -> int | None: ...

    def add(self, vectors: NDArray[np.float32], chunk_ids: Sequence[str]) -> None: ...

    def search(
        self,
        query_vector: NDArray[np.float32],
        top_k: int,
        allowed_chunk_ids: set[str] | None = None,
    ) -> list[tuple[str, float]]: ...

    def save(self, directory: Path) -> None: ...

    def load(self, directory: Path) -> None: ...


@runtime_checkable
class ChunkRepository(Protocol):
    """Optional lookup contract for persisted chunk records."""

    def get_chunks(self, chunk_ids: Sequence[str]) -> list[ChunkRecord]: ...

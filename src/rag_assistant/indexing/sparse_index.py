"""Sparse BM25 index with technical tokenization and safe JSON persistence (no pickle)."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

from rank_bm25 import BM25Okapi

from rag_assistant.domain.errors import IndexCorruptError
from rag_assistant.domain.models import ChunkRecord
from rag_assistant.indexing.tokenization import tokenize_technical


class BM25SparseIndex:
    """BM25Okapi wrapper handling empty corpora, zero-match queries, and document scoping."""

    FILENAME = "bm25_index.json"

    def __init__(self, *, tokenizer_version: str = "tech-v1") -> None:
        self._tokenizer_version = tokenizer_version
        self._chunk_ids: list[str] = []
        self._tokenized_corpus: list[list[str]] = []
        self._bm25: BM25Okapi | None = None

    @property
    def size(self) -> int:
        return len(self._chunk_ids)

    def build(self, chunks: Sequence[ChunkRecord]) -> None:
        self._chunk_ids = [chunk.chunk_id for chunk in chunks]
        self._tokenized_corpus = [
            tokenize_technical(chunk.text, include_subtokens=True) for chunk in chunks
        ]
        # Avoid BM25Okapi division-by-zero when corpus is empty or all docs tokenize to [].
        if self._chunk_ids and any(self._tokenized_corpus):
            self._bm25 = BM25Okapi(self._tokenized_corpus)
        else:
            self._bm25 = None

    def search(
        self,
        query: str,
        top_k: int,
        allowed_chunk_ids: set[str] | None = None,
    ) -> list[tuple[str, float]]:
        if self._bm25 is None or not self._chunk_ids or top_k <= 0:
            return []
        query_tokens = tokenize_technical(query, include_subtokens=True)
        if not query_tokens:
            return []
        raw_scores = self._bm25.get_scores(query_tokens)
        scored: list[tuple[str, float]] = []
        for chunk_id, raw_score in zip(self._chunk_ids, raw_scores, strict=True):
            if allowed_chunk_ids is not None and chunk_id not in allowed_chunk_ids:
                continue
            score = float(raw_score)
            if not math.isfinite(score) or score <= 0.0:
                continue
            scored.append((chunk_id, score))
        # Deterministic ordering: descending BM25 score, ascending chunk_id.
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_k]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "tokenizer_version": self._tokenizer_version,
            "chunk_ids": self._chunk_ids,
            "tokenized_corpus": self._tokenized_corpus,
        }
        (directory / self.FILENAME).write_text(json.dumps(payload), encoding="utf-8")

    def load(self, directory: Path) -> None:
        path = directory / self.FILENAME
        if not path.exists():
            raise IndexCorruptError(
                f"Missing BM25 index file: {path}",
                safe_message="Sparse BM25 index file is missing; rebuild required.",
            )
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise IndexCorruptError(
                f"Corrupt BM25 index JSON: {exc}",
                safe_message="Sparse BM25 index is corrupted; rebuild required.",
            ) from exc
        chunk_ids = data.get("chunk_ids")
        tokenized = data.get("tokenized_corpus")
        if (
            not isinstance(chunk_ids, list)
            or not isinstance(tokenized, list)
            or len(chunk_ids) != len(tokenized)
        ):
            raise IndexCorruptError(
                "BM25 index structure invalid or length mismatch.",
                safe_message="Sparse BM25 index is corrupted; rebuild required.",
            )
        self._tokenizer_version = str(data.get("tokenizer_version", self._tokenizer_version))
        self._chunk_ids = chunk_ids
        self._tokenized_corpus = tokenized
        if self._chunk_ids and any(self._tokenized_corpus):
            self._bm25 = BM25Okapi(self._tokenized_corpus)
        else:
            self._bm25 = None

"""FAISS dense vector store implementing the VectorStore protocol."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import faiss
import numpy as np
from numpy.typing import NDArray

from rag_assistant.domain.errors import IndexCorruptError, IndexIncompatibleError


class FaissVectorStore:
    """Exact inner-product FAISS store (cosine similarity on L2-normalized vectors)."""

    INDEX_FILENAME = "dense.faiss"
    IDS_FILENAME = "dense_ids.json"

    def __init__(self, *, dimension: int | None = None) -> None:
        self._dimension: int | None = dimension
        self._index: faiss.Index | None = (
            faiss.IndexFlatIP(dimension) if dimension is not None else None
        )
        self._chunk_ids: list[str] = []

    @property
    def size(self) -> int:
        return len(self._chunk_ids)

    @property
    def dimension(self) -> int | None:
        return self._dimension

    @property
    def chunk_ids(self) -> list[str]:
        return list(self._chunk_ids)

    def add(self, vectors: NDArray[np.float32], chunk_ids: Sequence[str]) -> None:
        if len(chunk_ids) == 0:
            return
        arr = np.ascontiguousarray(np.asarray(vectors, dtype=np.float32))
        if arr.ndim != 2:
            raise IndexIncompatibleError(
                f"Expected 2D embedding array, got shape {arr.shape}.",
                safe_message="Invalid embedding shape produced during indexing.",
            )
        if arr.shape[0] != len(chunk_ids):
            raise IndexIncompatibleError(
                f"Vector count {arr.shape[0]} does not match chunk ID count {len(chunk_ids)}.",
                safe_message="Embedding count does not match chunk count.",
            )
        if not np.isfinite(arr).all():
            raise IndexIncompatibleError(
                "Embedding array contains NaN or infinite values.",
                safe_message="Embedding model produced invalid numeric vectors.",
            )
        dim = int(arr.shape[1])
        if self._dimension is None:
            self._dimension = dim
            self._index = faiss.IndexFlatIP(dim)
        elif dim != self._dimension:
            raise IndexIncompatibleError(
                f"Embedding dimension mismatch: expected {self._dimension}, got {dim}.",
                safe_message="Embedding dimension mismatch detected; index rebuild required.",
            )
        assert self._index is not None
        self._index.add(arr)
        self._chunk_ids.extend(chunk_ids)

    def get_vectors(self) -> NDArray[np.float32]:
        """Reconstruct stored vectors for reuse across incremental rebuilds."""
        if self._index is None or self.size == 0 or self._dimension is None:
            dim = self._dimension or 0
            return np.zeros((0, dim), dtype=np.float32)
        return np.asarray(self._index.reconstruct_n(0, self.size), dtype=np.float32)

    def search(
        self,
        query_vector: NDArray[np.float32],
        top_k: int,
        allowed_chunk_ids: set[str] | None = None,
    ) -> list[tuple[str, float]]:
        if self._index is None or self.size == 0 or top_k <= 0:
            return []
        vec = np.ascontiguousarray(np.asarray(query_vector, dtype=np.float32).reshape(1, -1))
        if self._dimension is not None and vec.shape[1] != self._dimension:
            raise IndexIncompatibleError(
                f"Query vector dimension {vec.shape[1]} != index dimension {self._dimension}.",
                safe_message="Embedding dimension mismatch between query and index.",
            )
        if not np.isfinite(vec).all():
            raise IndexIncompatibleError(
                "Query vector contains NaN or infinite values.",
                safe_message="Embedding model produced an invalid query vector.",
            )

        # When filtering by document scope, search enough candidates to satisfy top_k.
        search_k = self.size if allowed_chunk_ids is not None else min(top_k, self.size)
        scores, indices = self._index.search(vec, search_k)
        results: list[tuple[str, float]] = []
        for raw_idx, raw_score in zip(indices[0].tolist(), scores[0].tolist(), strict=True):
            if raw_idx < 0 or raw_idx >= len(self._chunk_ids):
                continue
            chunk_id = self._chunk_ids[raw_idx]
            if allowed_chunk_ids is not None and chunk_id not in allowed_chunk_ids:
                continue
            score = float(raw_score)
            if not np.isfinite(score):
                continue
            results.append((chunk_id, score))
            if len(results) >= top_k:
                break
        # Deterministic tie-breaking: descending score, ascending chunk_id.
        results.sort(key=lambda item: (-item[1], item[0]))
        return results

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        ids_path = directory / self.IDS_FILENAME
        ids_path.write_text(json.dumps(self._chunk_ids, indent=2), encoding="utf-8")
        index_path = directory / self.INDEX_FILENAME
        if self._index is not None:
            faiss.write_index(self._index, str(index_path))
        elif self._dimension is not None:
            faiss.write_index(faiss.IndexFlatIP(self._dimension), str(index_path))

    def load(self, directory: Path) -> None:
        ids_path = directory / self.IDS_FILENAME
        index_path = directory / self.INDEX_FILENAME
        if not ids_path.exists():
            raise IndexCorruptError(
                f"Missing FAISS ID mapping file: {ids_path}",
                safe_message="Dense index metadata is missing; rebuild required.",
            )
        try:
            chunk_ids = json.loads(ids_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise IndexCorruptError(
                f"Corrupt FAISS ID mapping: {exc}",
                safe_message="Dense index metadata is corrupted; rebuild required.",
            ) from exc
        if not isinstance(chunk_ids, list) or not all(isinstance(x, str) for x in chunk_ids):
            raise IndexCorruptError(
                "FAISS ID mapping has invalid format.",
                safe_message="Dense index metadata is corrupted; rebuild required.",
            )
        if not index_path.exists():
            if len(chunk_ids) == 0:
                self._index = None
                self._chunk_ids = []
                return
            raise IndexCorruptError(
                f"Missing FAISS index binary: {index_path}",
                safe_message="Dense vector index file is missing; rebuild required.",
            )
        try:
            index = faiss.read_index(str(index_path))
        except Exception as exc:
            raise IndexCorruptError(
                f"Failed to read FAISS index: {exc}",
                safe_message="Dense vector index file is corrupted; rebuild required.",
            ) from exc
        if int(index.ntotal) != len(chunk_ids):
            raise IndexCorruptError(
                f"FAISS vector count {index.ntotal} != ID list length {len(chunk_ids)}.",
                safe_message="Dense index is out of sync; rebuild required.",
            )
        self._index = index
        self._dimension = int(index.d)
        self._chunk_ids = chunk_ids

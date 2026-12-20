"""Persistent hybrid index manager with manifest checks, embedding reuse, and atomic promotion."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from rag_assistant.domain.errors import IndexCorruptError, IndexIncompatibleError
from rag_assistant.domain.models import ChunkRecord, IndexManifest, utc_now
from rag_assistant.domain.protocols import EmbeddingProvider
from rag_assistant.indexing.sparse_index import BM25SparseIndex
from rag_assistant.indexing.vector_store import FaissVectorStore

INDEX_SCHEMA_VERSION = "1.0.0"


@dataclass(frozen=True)
class IndexBuildSummary:
    """Operational summary returned after building or updating the index."""

    document_count: int
    chunk_count: int
    embedded_chunks: int
    reused_chunks: int
    rebuilt_from_scratch: bool
    manifest: IndexManifest


class IndexStore:
    """Coordinates FAISS dense index, BM25 sparse index, chunks, and versioned manifest."""

    MANIFEST_FILENAME = "manifest.json"
    CHUNKS_FILENAME = "chunks.json"

    def __init__(
        self,
        *,
        indexes_dir: Path,
        embedder: EmbeddingProvider,
        chunk_size_tokens: int = 512,
        chunk_overlap_tokens: int = 64,
        tokenizer_version: str = "tech-v1",
        config_fingerprint: str,
        embedding_normalized: bool = True,
    ) -> None:
        self._indexes_dir = indexes_dir
        self._active_dir = indexes_dir / "active"
        self._embedder = embedder
        self._chunk_size_tokens = chunk_size_tokens
        self._chunk_overlap_tokens = chunk_overlap_tokens
        self._tokenizer_version = tokenizer_version
        self._config_fingerprint = config_fingerprint
        self._embedding_normalized = embedding_normalized

        self._manifest: IndexManifest | None = None
        self._chunks: dict[str, ChunkRecord] = {}
        self._dense = FaissVectorStore()
        self._sparse = BM25SparseIndex(tokenizer_version=tokenizer_version)

    @property
    def is_loaded(self) -> bool:
        return self._manifest is not None

    @property
    def manifest(self) -> IndexManifest | None:
        return self._manifest

    @property
    def dense_store(self) -> FaissVectorStore:
        return self._dense

    @property
    def sparse_index(self) -> BM25SparseIndex:
        return self._sparse

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def get_chunk(self, chunk_id: str) -> ChunkRecord | None:
        return self._chunks.get(chunk_id)

    def get_chunks(self, chunk_ids: Sequence[str]) -> list[ChunkRecord]:
        return [self._chunks[cid] for cid in chunk_ids if cid in self._chunks]

    def all_chunks(self) -> list[ChunkRecord]:
        return sorted(
            self._chunks.values(),
            key=lambda c: (c.document_id, c.page_number or 0, c.chunk_index, c.chunk_id),
        )

    def allowed_chunk_ids_for_documents(
        self, document_ids: Sequence[str] | None
    ) -> set[str] | None:
        if document_ids is None:
            return None
        doc_set = set(document_ids)
        return {cid for cid, chunk in self._chunks.items() if chunk.document_id in doc_set}

    def has_document_with_hash(self, document_id: str, content_hash: str) -> bool:
        if self._manifest is None:
            return False
        return self._manifest.document_hashes.get(document_id) == content_hash

    def load(self, *, require_compatible: bool = True) -> bool:
        """Load active index from disk; returns False if no index exists yet."""
        if not self._active_dir.exists():
            return False
        manifest_path = self._active_dir / self.MANIFEST_FILENAME
        chunks_path = self._active_dir / self.CHUNKS_FILENAME
        if not manifest_path.exists() or not chunks_path.exists():
            raise IndexCorruptError(
                "Active index directory is missing manifest.json or chunks.json.",
                safe_message="Persisted index is incomplete or corrupted; rebuild required.",
            )
        try:
            manifest = IndexManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise IndexCorruptError(
                f"Failed to parse index manifest: {exc}",
                safe_message="Index manifest is corrupted; rebuild required.",
            ) from exc

        if require_compatible:
            self._check_compatibility(manifest)

        try:
            raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
            chunks = [ChunkRecord.model_validate(item) for item in raw_chunks]
        except Exception as exc:
            raise IndexCorruptError(
                f"Failed to parse chunks.json: {exc}",
                safe_message="Index chunk store is corrupted; rebuild required.",
            ) from exc

        dense = FaissVectorStore()
        dense.load(self._active_dir)
        sparse = BM25SparseIndex(tokenizer_version=manifest.tokenizer_version)
        sparse.load(self._active_dir)

        if dense.size != len(chunks) or sparse.size != len(chunks):
            raise IndexCorruptError(
                "Dense, sparse, and chunk counts do not match.",
                safe_message="Index components are inconsistent; rebuild required.",
            )
        if dense.dimension is not None and dense.dimension != manifest.embedding_dim:
            raise IndexIncompatibleError(
                f"FAISS dim {dense.dimension} != manifest dim {manifest.embedding_dim}.",
                safe_message="Index embedding dimension mismatch; rebuild required.",
            )

        self._manifest = manifest
        self._chunks = {c.chunk_id: c for c in chunks}
        self._dense = dense
        self._sparse = sparse
        return True

    def _check_compatibility(self, manifest: IndexManifest) -> None:
        mismatches: list[str] = []
        if manifest.schema_version != INDEX_SCHEMA_VERSION:
            mismatches.append(f"schema {manifest.schema_version} != {INDEX_SCHEMA_VERSION}")
        if manifest.embedding_model != self._embedder.model_name:
            mismatches.append(
                f"embedding_model {manifest.embedding_model} != {self._embedder.model_name}"
            )
        if manifest.embedding_provider != self._embedder.provider_name:
            mismatches.append(
                f"embedding_provider {manifest.embedding_provider} "
                f"!= {self._embedder.provider_name}"
            )
        if manifest.chunk_size_tokens != self._chunk_size_tokens:
            mismatches.append(
                f"chunk_size_tokens {manifest.chunk_size_tokens} != {self._chunk_size_tokens}"
            )
        if manifest.chunk_overlap_tokens != self._chunk_overlap_tokens:
            mismatches.append(
                f"chunk_overlap_tokens {manifest.chunk_overlap_tokens} "
                f"!= {self._chunk_overlap_tokens}"
            )
        if manifest.config_fingerprint != self._config_fingerprint:
            mismatches.append("config_fingerprint mismatch")
        if mismatches:
            raise IndexIncompatibleError(
                "Incompatible index: " + "; ".join(mismatches),
                safe_message="Index settings or embedding model changed; safe rebuild required.",
                details={"mismatches": mismatches},
            )

    def upsert_documents(
        self,
        *,
        document_chunks: dict[str, list[ChunkRecord]],
        document_hashes: dict[str, str],
        force_rebuild: bool = False,
    ) -> IndexBuildSummary:
        """Add or update documents in the index, reusing embeddings for unchanged chunks."""
        rebuilt_from_scratch = force_rebuild or self._manifest is None
        existing_vectors_by_id: dict[str, NDArray[np.float32]] = {}
        if not rebuilt_from_scratch and self._manifest is not None:
            compatible = (
                self._manifest.config_fingerprint == self._config_fingerprint
                and self._manifest.embedding_model == self._embedder.model_name
                and self._manifest.embedding_provider == self._embedder.provider_name
            )
            if not compatible:
                rebuilt_from_scratch = True
            else:
                old_vectors = self._dense.get_vectors()
                for cid, vec in zip(self._dense.chunk_ids, old_vectors, strict=True):
                    existing_vectors_by_id[cid] = vec

        merged_chunks: dict[str, ChunkRecord] = {} if rebuilt_from_scratch else dict(self._chunks)
        merged_hashes: dict[str, str] = (
            {}
            if rebuilt_from_scratch
            else dict(self._manifest.document_hashes if self._manifest else {})
        )

        # Replace chunks for any updated document IDs.
        for doc_id, new_chunks in document_chunks.items():
            stale_ids = [cid for cid, c in merged_chunks.items() if c.document_id == doc_id]
            for cid in stale_ids:
                merged_chunks.pop(cid, None)
            for chunk in new_chunks:
                merged_chunks[chunk.chunk_id] = chunk
            if doc_id in document_hashes:
                merged_hashes[doc_id] = document_hashes[doc_id]

        ordered_chunks = sorted(
            merged_chunks.values(),
            key=lambda c: (c.document_id, c.page_number or 0, c.chunk_index, c.chunk_id),
        )
        return self._rebuild_and_promote(
            ordered_chunks=ordered_chunks,
            document_hashes=merged_hashes,
            existing_vectors_by_id=existing_vectors_by_id,
            rebuilt_from_scratch=rebuilt_from_scratch,
        )

    def delete_documents(self, document_ids: Sequence[str]) -> IndexBuildSummary:
        """Remove documents, their chunks, and vectors from the persisted index atomically."""
        drop_set = set(document_ids)
        existing_vectors_by_id: dict[str, NDArray[np.float32]] = {}
        old_vectors = self._dense.get_vectors()
        for cid, vec in zip(self._dense.chunk_ids, old_vectors, strict=True):
            existing_vectors_by_id[cid] = vec

        remaining_chunks = [
            c for c in self.all_chunks() if c.document_id not in drop_set
        ]
        remaining_hashes = {
            doc_id: h
            for doc_id, h in (self._manifest.document_hashes if self._manifest else {}).items()
            if doc_id not in drop_set
        }
        return self._rebuild_and_promote(
            ordered_chunks=remaining_chunks,
            document_hashes=remaining_hashes,
            existing_vectors_by_id=existing_vectors_by_id,
            rebuilt_from_scratch=False,
        )

    def _rebuild_and_promote(
        self,
        *,
        ordered_chunks: list[ChunkRecord],
        document_hashes: dict[str, str],
        existing_vectors_by_id: dict[str, NDArray[np.float32]],
        rebuilt_from_scratch: bool,
    ) -> IndexBuildSummary:
        reused_chunks = 0
        to_embed_indices: list[int] = []
        to_embed_texts: list[str] = []
        final_vectors: list[NDArray[np.float32] | None] = [None] * len(ordered_chunks)

        for idx, chunk in enumerate(ordered_chunks):
            old_chunk = self._chunks.get(chunk.chunk_id)
            old_hash = old_chunk.metadata.get("content_hash") if old_chunk else None
            new_hash = chunk.metadata.get("content_hash")
            can_reuse = (
                not rebuilt_from_scratch
                and old_chunk is not None
                and old_chunk.text == chunk.text
                and old_hash == new_hash
                and chunk.chunk_id in existing_vectors_by_id
            )
            if can_reuse:
                final_vectors[idx] = existing_vectors_by_id[chunk.chunk_id]
                reused_chunks += 1
            else:
                to_embed_indices.append(idx)
                to_embed_texts.append(chunk.text)

        embedded_chunks = len(to_embed_texts)
        if to_embed_texts:
            new_matrix = self._embedder.embed_texts(to_embed_texts)
            for idx, vec in zip(to_embed_indices, new_matrix, strict=True):
                final_vectors[idx] = vec

        if ordered_chunks:
            matrix = np.vstack([v for v in final_vectors if v is not None]).astype(np.float32)
            embedding_dim = int(matrix.shape[1])
        else:
            embedding_dim = self._dense.dimension or self._embedder.dimension
            matrix = np.zeros((0, embedding_dim), dtype=np.float32)

        dense = FaissVectorStore(dimension=embedding_dim)
        if ordered_chunks:
            dense.add(matrix, [c.chunk_id for c in ordered_chunks])

        sparse = BM25SparseIndex(tokenizer_version=self._tokenizer_version)
        sparse.build(ordered_chunks)

        now = utc_now()
        created_at = (
            self._manifest.created_at
            if self._manifest and not rebuilt_from_scratch
            else now
        )
        manifest = IndexManifest(
            schema_version=INDEX_SCHEMA_VERSION,
            created_at=created_at,
            updated_at=now,
            embedding_provider=self._embedder.provider_name,
            embedding_model=self._embedder.model_name,
            embedding_dim=embedding_dim,
            embedding_normalized=self._embedding_normalized,
            chunk_size_tokens=self._chunk_size_tokens,
            chunk_overlap_tokens=self._chunk_overlap_tokens,
            tokenizer_version=self._tokenizer_version,
            document_count=len(document_hashes),
            chunk_count=len(ordered_chunks),
            document_hashes=dict(sorted(document_hashes.items())),
            config_fingerprint=self._config_fingerprint,
        )

        self._atomic_promote(manifest=manifest, chunks=ordered_chunks, dense=dense, sparse=sparse)

        self._manifest = manifest
        self._chunks = {c.chunk_id: c for c in ordered_chunks}
        self._dense = dense
        self._sparse = sparse

        return IndexBuildSummary(
            document_count=manifest.document_count,
            chunk_count=manifest.chunk_count,
            embedded_chunks=embedded_chunks,
            reused_chunks=reused_chunks,
            rebuilt_from_scratch=rebuilt_from_scratch,
            manifest=manifest,
        )

    def _atomic_promote(
        self,
        *,
        manifest: IndexManifest,
        chunks: list[ChunkRecord],
        dense: FaissVectorStore,
        sparse: BM25SparseIndex,
    ) -> None:
        """Write index artifacts to a temp dir, then swap into ``active/`` safely."""
        self._indexes_dir.mkdir(parents=True, exist_ok=True)
        staging_dir = Path(tempfile.mkdtemp(dir=self._indexes_dir, prefix=".staging_"))
        backup_dir = self._indexes_dir / ".previous_backup"
        try:
            dense.save(staging_dir)
            sparse.save(staging_dir)
            (staging_dir / self.CHUNKS_FILENAME).write_text(
                json.dumps([c.model_dump(mode="json") for c in chunks], indent=2),
                encoding="utf-8",
            )
            (staging_dir / self.MANIFEST_FILENAME).write_text(
                manifest.model_dump_json(indent=2),
                encoding="utf-8",
            )

            # Remove stale backup if present.
            if backup_dir.exists():
                shutil.rmtree(backup_dir)

            had_active = self._active_dir.exists()
            if had_active:
                os.replace(self._active_dir, backup_dir)
            try:
                os.replace(staging_dir, self._active_dir)
            except Exception:
                # Roll back previous valid index immediately.
                if had_active and backup_dir.exists() and not self._active_dir.exists():
                    os.replace(backup_dir, self._active_dir)
                raise

            if backup_dir.exists():
                shutil.rmtree(backup_dir)
        except Exception:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            raise

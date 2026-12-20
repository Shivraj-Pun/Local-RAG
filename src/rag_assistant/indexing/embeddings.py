"""Embedding providers: deterministic local test embedder and lazy sentence-transformers adapter."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from rag_assistant.domain.errors import ProviderUnavailableError
from rag_assistant.indexing.tokenization import tokenize_technical


def l2_normalize(matrix: NDArray[np.float32]) -> NDArray[np.float32]:
    """Safely L2-normalize a 2D float32 array without producing NaNs on zero vectors."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / safe_norms).astype(np.float32)


class DeterministicHashEmbedder:
    """Fast, offline, deterministic feature-hashing embedder for tests and CI.

    Uses signed hashing over technical tokens and character 3-grams so semantically
    related or typo/inflection-adjacent strings share non-zero cosine similarity
    without loading ML weights or using the GPU.
    """

    def __init__(
        self,
        *,
        dimension: int = 256,
        model_name: str = "deterministic-hash-v1",
        normalize: bool = True,
    ) -> None:
        if dimension < 16:
            raise ValueError("dimension must be >= 16")
        self._dimension = dimension
        self._model_name = model_name
        self._normalize = normalize

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def provider_name(self) -> str:
        return "mock"

    @property
    def dimension(self) -> int:
        return self._dimension

    def _encode_one(self, text: str) -> NDArray[np.float32]:
        vec = np.zeros(self._dimension, dtype=np.float32)
        tokens = tokenize_technical(text, include_subtokens=True)
        for tok in tokens:
            self._add_feature(vec, f"w:{tok}", 2.0)
            if len(tok) >= 3:
                for idx in range(len(tok) - 2):
                    self._add_feature(vec, f"c:{tok[idx : idx + 3]}", 0.4)
        return vec

    def _add_feature(self, vec: NDArray[np.float32], feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        bucket = val % self._dimension
        sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
        vec[bucket] += sign * weight

    def embed_texts(self, texts: Sequence[str]) -> NDArray[np.float32]:
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        matrix = np.vstack([self._encode_one(text) for text in texts]).astype(np.float32)
        return l2_normalize(matrix) if self._normalize else matrix

    def embed_query(self, query: str) -> NDArray[np.float32]:
        vec: NDArray[np.float32] = np.asarray(self.embed_texts([query])[0], dtype=np.float32)
        return vec


def resolve_device(requested: str) -> str:
    """Resolve ``auto`` safely without crashing when CUDA/MPS is unavailable."""
    if requested != "auto":
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


class SentenceTransformerEmbedder:
    """Lazy-loading, batched sentence-transformers embedding adapter."""

    def __init__(
        self,
        *,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        device: str = "cpu",
        batch_size: int = 16,
        normalize: bool = True,
    ) -> None:
        self._model_name = model_name
        self._device = resolve_device(device)
        self._batch_size = max(1, batch_size)
        self._normalize = normalize
        self._model: object | None = None
        self._dimension: int | None = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def provider_name(self) -> str:
        return "sentence_transformers"

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            model = self._load_model()
            dim_fn = getattr(model, "get_embedding_dimension", None) or getattr(
                model, "get_sentence_embedding_dimension", None
            )
            if callable(dim_fn):
                dim = dim_fn()
                if isinstance(dim, int) and dim > 0:
                    self._dimension = dim
            if self._dimension is None:
                sample = self.embed_texts(["dimension probe"])
                self._dimension = int(sample.shape[1])
        return self._dimension

    def _load_model(self) -> object:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name, device=self._device)
        except Exception as exc:
            raise ProviderUnavailableError(
                f"Failed to load embedding model {self._model_name!r}: {exc}",
                safe_message=(
                    f"Embedding model '{self._model_name}' could not be loaded on device "
                    f"'{self._device}'. Check installation or local cache."
                ),
            ) from exc
        return self._model

    def embed_texts(self, texts: Sequence[str]) -> NDArray[np.float32]:
        if not texts:
            dim = self._dimension or 0
            return np.zeros((0, dim), dtype=np.float32)
        model = self._load_model()
        encode_fn = model.encode  # type: ignore[attr-defined]
        raw = encode_fn(
            list(texts),
            batch_size=self._batch_size,
            show_progress_bar=False,
            normalize_embeddings=self._normalize,
            convert_to_numpy=True,
        )
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if self._normalize:
            arr = l2_normalize(arr)
        self._dimension = int(arr.shape[1])
        return arr

    def embed_query(self, query: str) -> NDArray[np.float32]:
        vec: NDArray[np.float32] = np.asarray(self.embed_texts([query])[0], dtype=np.float32)
        return vec

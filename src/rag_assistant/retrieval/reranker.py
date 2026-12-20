"""Reranker adapters: deterministic lexical mock and lazy cross-encoder."""

from __future__ import annotations

from collections.abc import Sequence

from rag_assistant.domain.errors import ProviderUnavailableError
from rag_assistant.indexing.embeddings import resolve_device
from rag_assistant.indexing.tokenization import content_terms


class MockLexicalReranker:
    """Deterministic offline reranker scoring token overlap + exact phrase bonus."""

    def __init__(self, *, model_name: str = "mock-lexical-reranker-v1") -> None:
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def provider_name(self) -> str:
        return "mock"

    def score_pairs(self, query: str, passages: Sequence[str]) -> list[float]:
        q_terms = content_terms(query)
        q_lower = query.strip().lower()
        scores: list[float] = []
        for passage in passages:
            if not q_terms:
                scores.append(0.0)
                continue
            p_terms = content_terms(passage)
            overlap = len(q_terms & p_terms) / len(q_terms)
            phrase_bonus = 0.25 if (len(q_lower) >= 6 and q_lower in passage.lower()) else 0.0
            scores.append(round(overlap + phrase_bonus, 6))
        return scores


class CrossEncoderReranker:
    """Lazy-loading sentence-transformers CrossEncoder adapter."""

    def __init__(
        self,
        *,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str = "cpu",
        batch_size: int = 16,
    ) -> None:
        self._model_name = model_name
        self._device = resolve_device(device)
        self._batch_size = max(1, batch_size)
        self._model: object | None = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def provider_name(self) -> str:
        return "cross_encoder"

    def _load_model(self) -> object:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self._model_name, device=self._device)
        except Exception as exc:
            raise ProviderUnavailableError(
                f"Failed to load cross-encoder {self._model_name!r}: {exc}",
                safe_message=(
                    f"Reranker model '{self._model_name}' could not be loaded on device "
                    f"'{self._device}'."
                ),
            ) from exc
        return self._model

    def score_pairs(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        model = self._load_model()
        predict_fn = model.predict  # type: ignore[attr-defined]
        pairs = [(query, passage) for passage in passages]
        raw = predict_fn(pairs, batch_size=self._batch_size, show_progress_bar=False)
        return [float(x) for x in raw]

"""Hybrid retrieval service combining dense FAISS, sparse BM25, RRF fusion, and reranking."""

from __future__ import annotations

from collections.abc import Sequence

from rag_assistant.domain.errors import ProviderUnavailableError
from rag_assistant.domain.models import RetrievalResult
from rag_assistant.domain.protocols import EmbeddingProvider, RerankerProvider
from rag_assistant.indexing.store import IndexStore
from rag_assistant.observability.tracing import TraceCollector
from rag_assistant.retrieval.fusion import reciprocal_rank_fusion


class HybridRetriever:
    """Executes bounded hybrid retrieval with graceful degradation and operational tracing."""

    def __init__(
        self,
        *,
        index_store: IndexStore,
        embedder: EmbeddingProvider,
        reranker: RerankerProvider | None = None,
        dense_top_k: int = 20,
        sparse_top_k: int = 20,
        rrf_k: int = 60,
        rerank_top_k: int = 20,
        final_top_k: int = 5,
    ) -> None:
        self._index_store = index_store
        self._embedder = embedder
        self._reranker = reranker
        self._dense_top_k = dense_top_k
        self._sparse_top_k = sparse_top_k
        self._rrf_k = rrf_k
        self._rerank_top_k = rerank_top_k
        self._final_top_k = final_top_k

    def retrieve(
        self,
        query: str,
        *,
        document_scope: Sequence[str] | None = None,
        top_k: int | None = None,
        mode: str = "hybrid_rerank",
        trace: TraceCollector | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve chunks deterministically using one of:
        ``dense``, ``sparse``, ``hybrid``, or ``hybrid_rerank``.
        """
        cleaned_query = query.strip()
        final_k = top_k if top_k is not None else self._final_top_k
        if not cleaned_query or final_k <= 0 or self._index_store.chunk_count == 0:
            if trace is not None:
                trace.record(
                    "retrieval.empty",
                    reason="empty_query_or_index",
                    chunk_count=self._index_store.chunk_count,
                )
            return []

        allowed_ids = self._index_store.allowed_chunk_ids_for_documents(document_scope)
        if allowed_ids is not None and len(allowed_ids) == 0:
            if trace is not None:
                trace.record("retrieval.empty", reason="empty_document_scope")
            return []

        dense_results: list[tuple[str, float]] = []
        sparse_results: list[tuple[str, float]] = []

        if mode in {"dense", "hybrid", "hybrid_rerank"}:
            dense_k = final_k if mode == "dense" else self._dense_top_k
            if trace is not None:
                with trace.stage("retrieval.dense") as attrs:
                    dense_results = self._run_dense(cleaned_query, dense_k, allowed_ids)
                    attrs["candidate_count"] = len(dense_results)
            else:
                dense_results = self._run_dense(cleaned_query, dense_k, allowed_ids)

        if mode in {"sparse", "hybrid", "hybrid_rerank"}:
            sparse_k = final_k if mode == "sparse" else self._sparse_top_k
            if trace is not None:
                with trace.stage("retrieval.sparse") as attrs:
                    sparse_results = self._index_store.sparse_index.search(
                        cleaned_query, sparse_k, allowed_chunk_ids=allowed_ids
                    )
                    attrs["candidate_count"] = len(sparse_results)
            else:
                sparse_results = self._index_store.sparse_index.search(
                    cleaned_query, sparse_k, allowed_chunk_ids=allowed_ids
                )

        if mode == "dense":
            return self._build_single_mode_results(dense_results, method="dense")[:final_k]
        if mode == "sparse":
            return self._build_single_mode_results(sparse_results, method="sparse")[:final_k]

        pool_size = max(final_k, self._rerank_top_k) if mode == "hybrid_rerank" else final_k
        if trace is not None:
            with trace.stage("retrieval.fusion", rrf_k=self._rrf_k) as attrs:
                fused = reciprocal_rank_fusion(
                    dense_results, sparse_results, rrf_k=self._rrf_k, top_k=pool_size
                )
                attrs["fused_count"] = len(fused)
        else:
            fused = reciprocal_rank_fusion(
                dense_results, sparse_results, rrf_k=self._rrf_k, top_k=pool_size
            )

        results: list[RetrievalResult] = []
        for item in fused:
            chunk = self._index_store.get_chunk(item.chunk_id)
            if chunk is None:
                continue
            results.append(
                RetrievalResult(
                    chunk=chunk,
                    dense_rank=item.dense_rank,
                    dense_score=item.dense_score,
                    sparse_rank=item.sparse_rank,
                    sparse_score=item.sparse_score,
                    fused_score=item.fused_score,
                    retrieval_method="hybrid",
                )
            )

        if mode == "hybrid_rerank" and self._reranker is not None and results:
            try:
                if trace is not None:
                    with trace.stage("retrieval.rerank") as attrs:
                        scores = self._reranker.score_pairs(
                            cleaned_query, [r.chunk.text for r in results]
                        )
                        attrs["reranked_count"] = len(scores)
                        attrs["model"] = self._reranker.model_name
                else:
                    scores = self._reranker.score_pairs(
                        cleaned_query, [r.chunk.text for r in results]
                    )
                if len(scores) == len(results):
                    reranked = [
                        r.model_copy(
                            update={
                                "reranker_score": float(score),
                                "retrieval_method": "hybrid+rerank",
                            }
                        )
                        for r, score in zip(results, scores, strict=True)
                    ]
                    reranked.sort(
                        key=lambda r: (
                            -(r.reranker_score if r.reranker_score is not None else -1e9),
                            -(r.fused_score if r.fused_score is not None else 0.0),
                            r.chunk.chunk_id,
                        )
                    )
                    results = reranked
            except ProviderUnavailableError as exc:
                if trace is not None:
                    trace.record("retrieval.rerank_fallback", reason=exc.error_code)

        return results[:final_k]

    def sample_corpus_overview(
        self,
        *,
        document_scope: Sequence[str] | None = None,
        max_chunks: int = 12,
        trace: TraceCollector | None = None,
    ) -> list[RetrievalResult]:
        """Deterministically sample representative chunks evenly across all scoped documents.

        Used for broad overview/topic-listing queries where standard top-k similarity
        search would miss documents or fail lexical overlap checks.
        """
        if max_chunks <= 0 or self._index_store.chunk_count == 0:
            return []
        allowed_ids = self._index_store.allowed_chunk_ids_for_documents(document_scope)
        if allowed_ids is not None and len(allowed_ids) == 0:
            return []

        by_doc: dict[str, list[RetrievalResult]] = {}
        for chunk in self._index_store.all_chunks():
            if allowed_ids is not None and chunk.chunk_id not in allowed_ids:
                continue
            by_doc.setdefault(chunk.document_id, []).append(
                RetrievalResult(chunk=chunk, retrieval_method="corpus_overview")
            )
        if not by_doc:
            return []

        # Evenly pick evenly-spaced chunks from each document in round-robin order.
        doc_keys = sorted(by_doc)
        per_doc_quota = max(1, (max_chunks + len(doc_keys) - 1) // len(doc_keys))
        sampled_lists: list[list[RetrievalResult]] = []
        for doc_id in doc_keys:
            items = by_doc[doc_id]
            if len(items) <= per_doc_quota:
                sampled_lists.append(items)
            else:
                step = (len(items) - 1) / max(1, per_doc_quota - 1)
                indices = sorted({round(i * step) for i in range(per_doc_quota)})
                sampled_lists.append([items[i] for i in indices])

        selected: list[RetrievalResult] = []
        max_len = max(len(lst) for lst in sampled_lists)
        for idx in range(max_len):
            for lst in sampled_lists:
                if idx < len(lst) and len(selected) < max_chunks:
                    selected.append(lst[idx])

        if trace is not None:
            trace.record(
                "retrieval.overview_sample",
                document_count=len(doc_keys),
                chunk_count=len(selected),
            )
        return selected

    def _run_dense(
        self, query: str, top_k: int, allowed_ids: set[str] | None
    ) -> list[tuple[str, float]]:
        query_vec = self._embedder.embed_query(query)
        return self._index_store.dense_store.search(
            query_vec, top_k, allowed_chunk_ids=allowed_ids
        )

    def _build_single_mode_results(
        self, hits: Sequence[tuple[str, float]], *, method: str
    ) -> list[RetrievalResult]:
        output: list[RetrievalResult] = []
        for rank, (chunk_id, score) in enumerate(hits, start=1):
            chunk = self._index_store.get_chunk(chunk_id)
            if chunk is None:
                continue
            if method == "dense":
                output.append(
                    RetrievalResult(
                        chunk=chunk,
                        dense_rank=rank,
                        dense_score=float(score),
                        retrieval_method="dense",
                    )
                )
            else:
                output.append(
                    RetrievalResult(
                        chunk=chunk,
                        sparse_rank=rank,
                        sparse_score=float(score),
                        retrieval_method="sparse",
                    )
                )
        return output

"""Deterministic Reciprocal Rank Fusion (RRF) for hybrid dense + sparse retrieval."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class FusedCandidate:
    chunk_id: str
    fused_score: float
    dense_rank: int | None
    dense_score: float | None
    sparse_rank: int | None
    sparse_score: float | None


def reciprocal_rank_fusion(
    dense_results: Sequence[tuple[str, float]],
    sparse_results: Sequence[tuple[str, float]],
    *,
    rrf_k: int = 60,
    top_k: int = 20,
) -> list[FusedCandidate]:
    """Combine dense and sparse ranked lists with deterministic tie-breaking.

    Duplicates within a single input list keep their best (earliest) rank.
    """
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")
    if top_k <= 0 or (not dense_results and not sparse_results):
        return []

    dense_info: dict[str, tuple[int, float]] = {}
    for chunk_id, score in dense_results:
        if chunk_id not in dense_info:
            dense_info[chunk_id] = (len(dense_info) + 1, float(score))

    sparse_info: dict[str, tuple[int, float]] = {}
    for chunk_id, score in sparse_results:
        if chunk_id not in sparse_info:
            sparse_info[chunk_id] = (len(sparse_info) + 1, float(score))

    all_ids = set(dense_info) | set(sparse_info)
    fused: list[FusedCandidate] = []
    for chunk_id in all_ids:
        d_rank, d_score = dense_info.get(chunk_id, (None, None))
        s_rank, s_score = sparse_info.get(chunk_id, (None, None))
        score = 0.0
        if d_rank is not None:
            score += 1.0 / (rrf_k + d_rank)
        if s_rank is not None:
            score += 1.0 / (rrf_k + s_rank)
        fused.append(
            FusedCandidate(
                chunk_id=chunk_id,
                fused_score=score,
                dense_rank=d_rank,
                dense_score=d_score,
                sparse_rank=s_rank,
                sparse_score=s_score,
            )
        )

    # Deterministic order: higher fused score, better best rank, lexicographical chunk_id.
    fused.sort(
        key=lambda c: (
            -c.fused_score,
            min(c.dense_rank or 10**9, c.sparse_rank or 10**9),
            c.chunk_id,
        )
    )
    return fused[:top_k]

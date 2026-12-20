"""Retrieval and citation evaluation metrics (Recall@k, MRR, nDCG, Context P/R)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def _dedupe_preserve_order(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of relevant items found in the top-k unique retrieved results."""
    if not relevant_ids or k <= 0:
        return 0.0
    top_k = set(_dedupe_preserve_order(retrieved_ids)[:k])
    return len(top_k & relevant_ids) / len(relevant_ids)


def hit_rate_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """1.0 if at least one relevant item appears in top-k, else 0.0."""
    if not relevant_ids or k <= 0:
        return 0.0
    top_k = set(_dedupe_preserve_order(retrieved_ids)[:k])
    return 1.0 if (top_k & relevant_ids) else 0.0


def mrr_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Reciprocal rank of the first relevant item within top-k."""
    if not relevant_ids or k <= 0:
        return 0.0
    for rank, item_id in enumerate(_dedupe_preserve_order(retrieved_ids)[:k], start=1):
        if item_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevance_grades: Mapping[str, float],
    k: int,
) -> float:
    """Normalized Discounted Cumulative Gain at k using graded relevance labels."""
    if not relevance_grades or k <= 0:
        return 0.0
    top_k = _dedupe_preserve_order(retrieved_ids)[:k]
    dcg = 0.0
    for rank, item_id in enumerate(top_k, start=1):
        gain = max(0.0, float(relevance_grades.get(item_id, 0.0)))
        if gain > 0.0:
            dcg += (2.0**gain - 1.0) / math.log2(rank + 1.0)
    ideal_gains = sorted((max(0.0, float(g)) for g in relevance_grades.values()), reverse=True)[:k]
    idcg = sum(
        (2.0**gain - 1.0) / math.log2(rank + 1.0)
        for rank, gain in enumerate(ideal_gains, start=1)
        if gain > 0.0
    )
    if idcg <= 0.0:
        return 0.0
    return dcg / idcg


def context_precision_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Proportion of top-k retrieved items that are relevant."""
    if k <= 0:
        return 0.0
    top_k = _dedupe_preserve_order(retrieved_ids)[:k]
    if not top_k or not relevant_ids:
        return 0.0
    hits = sum(1 for item_id in top_k if item_id in relevant_ids)
    return hits / len(top_k)


def context_recall_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Alias for Recall@k measuring proportion of required evidence retrieved."""
    return recall_at_k(retrieved_ids, relevant_ids, k)

"""Repeatable retrieval & agent benchmark runner and threshold calibration helper."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from rag_assistant.domain.models import AgentResponseStatus
from rag_assistant.evaluation.metrics import (
    context_precision_at_k,
    context_recall_at_k,
    mrr_at_k,
    ndcg_at_k,
)
from rag_assistant.retrieval.service import HybridRetriever

Answerability = Literal["answerable", "unanswerable", "ambiguous"]


class EvidenceRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_key: str
    page: int = Field(ge=1)
    grade: float = Field(default=1.0, ge=0.0)


class BenchmarkQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    category: str
    question: str
    answerability: Answerability
    expected_evidence: list[EvidenceRef] = Field(default_factory=list)
    key_facts: list[str] = Field(default_factory=list)
    history: list[str] = Field(default_factory=list)


class ModeMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: str
    sample_count: int
    k: int
    recall_at_k: float
    mrr_at_k: float
    ndcg_at_k: float
    context_precision_at_k: float
    context_recall_at_k: float
    avg_latency_ms: float
    p95_latency_ms: float


class CalibrationCurveSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sample_count: int
    relevant_count: int
    irrelevant_count: int
    relevant_min: float | None = None
    relevant_median: float | None = None
    irrelevant_max: float | None = None
    irrelevant_median: float | None = None
    best_threshold: float | None = None
    best_f1: float | None = None
    precision_at_best: float | None = None
    recall_at_best: float | None = None


def load_benchmark_questions(path: Path) -> list[BenchmarkQuestion]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [BenchmarkQuestion.model_validate(item) for item in raw]


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


def _page_key(doc_id: str, page_number: int | None, id_to_doc_key: dict[str, str]) -> str:
    doc_key = id_to_doc_key.get(doc_id, doc_id)
    return f"{doc_key}:p{page_number or 0}"


def evaluate_retrieval_modes(
    *,
    retriever: HybridRetriever,
    questions: Sequence[BenchmarkQuestion],
    id_to_doc_key: dict[str, str],
    modes: Sequence[str] = ("dense", "sparse", "hybrid", "hybrid_rerank"),
    k: int = 5,
) -> list[ModeMetrics]:
    """Evaluate retrieval modes identically across all answerable benchmark questions."""
    answerable = [
        q
        for q in questions
        if q.answerability == "answerable" and q.expected_evidence and not q.history
    ]
    summaries: list[ModeMetrics] = []
    for mode in modes:
        recalls: list[float] = []
        mrrs: list[float] = []
        ndcgs: list[float] = []
        precisions: list[float] = []
        latencies: list[float] = []

        for q in answerable:
            relevant_keys = {f"{ev.doc_key}:p{ev.page}" for ev in q.expected_evidence}
            grades = {f"{ev.doc_key}:p{ev.page}": ev.grade for ev in q.expected_evidence}

            t0 = time.perf_counter()
            results = retriever.retrieve(q.question, top_k=k, mode=mode)
            latencies.append((time.perf_counter() - t0) * 1000.0)

            retrieved_keys = [
                _page_key(r.chunk.document_id, r.chunk.page_number, id_to_doc_key) for r in results
            ]
            recalls.append(context_recall_at_k(retrieved_keys, relevant_keys, k))
            mrrs.append(mrr_at_k(retrieved_keys, relevant_keys, k))
            ndcgs.append(ndcg_at_k(retrieved_keys, grades, k))
            precisions.append(context_precision_at_k(retrieved_keys, relevant_keys, k))

        n = len(answerable) or 1
        summaries.append(
            ModeMetrics(
                mode=mode,
                sample_count=len(answerable),
                k=k,
                recall_at_k=round(sum(recalls) / n, 4),
                mrr_at_k=round(sum(mrrs) / n, 4),
                ndcg_at_k=round(sum(ndcgs) / n, 4),
                context_precision_at_k=round(sum(precisions) / n, 4),
                context_recall_at_k=round(sum(recalls) / n, 4),
                avg_latency_ms=round(sum(latencies) / n, 3),
                p95_latency_ms=round(_percentile(latencies, 95.0), 3),
            )
        )
    return summaries


def compute_calibration_curve(
    scores_and_labels: Sequence[tuple[float, bool]],
) -> CalibrationCurveSummary:
    """Inspect relevant vs irrelevant reranker score distributions and F1-optimal threshold."""
    rel = sorted(score for score, is_rel in scores_and_labels if is_rel)
    irr = sorted(score for score, is_rel in scores_and_labels if not is_rel)
    if not rel or not irr:
        return CalibrationCurveSummary(
            sample_count=len(scores_and_labels),
            relevant_count=len(rel),
            irrelevant_count=len(irr),
            relevant_min=rel[0] if rel else None,
            relevant_median=rel[len(rel) // 2] if rel else None,
            irrelevant_max=irr[-1] if irr else None,
            irrelevant_median=irr[len(irr) // 2] if irr else None,
        )

    candidates = sorted({s for s, _ in scores_and_labels})
    best_t = candidates[0]
    best_f1 = -1.0
    best_p = 0.0
    best_r = 0.0

    for threshold in candidates:
        tp = sum(1 for s, is_rel in scores_and_labels if s >= threshold and is_rel)
        fp = sum(1 for s, is_rel in scores_and_labels if s >= threshold and not is_rel)
        fn = sum(1 for s, is_rel in scores_and_labels if s < threshold and is_rel)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_t = threshold
            best_p = precision
            best_r = recall

    return CalibrationCurveSummary(
        sample_count=len(scores_and_labels),
        relevant_count=len(rel),
        irrelevant_count=len(irr),
        relevant_min=round(rel[0], 4),
        relevant_median=round(rel[len(rel) // 2], 4),
        irrelevant_max=round(irr[-1], 4),
        irrelevant_median=round(irr[len(irr) // 2], 4),
        best_threshold=round(best_t, 4),
        best_f1=round(best_f1, 4),
        precision_at_best=round(best_p, 4),
        recall_at_best=round(best_r, 4),
    )


def summarize_agent_behavior(
    statuses: Sequence[tuple[BenchmarkQuestion, AgentResponseStatus, int]],
) -> dict[str, object]:
    """Compute abstention accuracy, clarification accuracy, and citation validity rate."""
    unanswerable = [item for item in statuses if item[0].answerability == "unanswerable"]
    ambiguous = [item for item in statuses if item[0].answerability == "ambiguous"]
    answerable = [item for item in statuses if item[0].answerability == "answerable"]

    abst_ok = sum(1 for _, st, _ in unanswerable if st == AgentResponseStatus.ABSTAINED)
    clar_ok = sum(
        1 for _, st, _ in ambiguous if st == AgentResponseStatus.CLARIFICATION_REQUIRED
    )
    ans_with_cit = sum(
        1 for _, st, cit_count in answerable if st == AgentResponseStatus.ANSWERED and cit_count > 0
    )

    return {
        "answerable_count": len(answerable),
        "answerable_with_citations": ans_with_cit,
        "answerable_citation_rate": round(ans_with_cit / len(answerable), 4)
        if answerable
        else None,
        "unanswerable_count": len(unanswerable),
        "abstention_correct": abst_ok,
        "abstention_rate": round(abst_ok / len(unanswerable), 4) if unanswerable else None,
        "ambiguous_count": len(ambiguous),
        "clarification_correct": clar_ok,
        "clarification_rate": round(clar_ok / len(ambiguous), 4) if ambiguous else None,
    }

"""Evaluation datasets, retrieval metrics, benchmark runner, and calibration helpers."""

from rag_assistant.evaluation.benchmark import (
    BenchmarkQuestion,
    CalibrationCurveSummary,
    EvidenceRef,
    ModeMetrics,
    compute_calibration_curve,
    evaluate_retrieval_modes,
    load_benchmark_questions,
    summarize_agent_behavior,
)
from rag_assistant.evaluation.corpus import (
    SYNTHETIC_BENCHMARK_DOCS,
    SyntheticDocSpec,
    materialize_benchmark_corpus,
)
from rag_assistant.evaluation.metrics import (
    context_precision_at_k,
    context_recall_at_k,
    hit_rate_at_k,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)

__all__ = [
    "SYNTHETIC_BENCHMARK_DOCS",
    "BenchmarkQuestion",
    "CalibrationCurveSummary",
    "EvidenceRef",
    "ModeMetrics",
    "SyntheticDocSpec",
    "compute_calibration_curve",
    "context_precision_at_k",
    "context_recall_at_k",
    "evaluate_retrieval_modes",
    "hit_rate_at_k",
    "load_benchmark_questions",
    "materialize_benchmark_corpus",
    "mrr_at_k",
    "ndcg_at_k",
    "recall_at_k",
    "summarize_agent_behavior",
]

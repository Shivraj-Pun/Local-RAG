"""Hybrid retrieval: RRF fusion, reranking, evidence assessment, and service."""

from rag_assistant.retrieval.evidence import EvidenceAssessor, load_calibration_metadata
from rag_assistant.retrieval.fusion import FusedCandidate, reciprocal_rank_fusion
from rag_assistant.retrieval.reranker import CrossEncoderReranker, MockLexicalReranker
from rag_assistant.retrieval.service import HybridRetriever

__all__ = [
    "CrossEncoderReranker",
    "EvidenceAssessor",
    "FusedCandidate",
    "HybridRetriever",
    "MockLexicalReranker",
    "load_calibration_metadata",
    "reciprocal_rank_fusion",
]

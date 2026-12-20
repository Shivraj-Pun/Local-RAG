"""Evidence sufficiency assessment without hard-coded universal reranker thresholds."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from rag_assistant.domain.errors import ConfigurationError
from rag_assistant.domain.models import CalibrationMetadata, EvidenceAssessment, RetrievalResult
from rag_assistant.indexing.tokenization import content_terms


def load_calibration_metadata(path: Path, *, expected_model: str) -> CalibrationMetadata:
    """Load and verify model-specific reranker calibration metadata."""
    if not path.exists():
        raise ConfigurationError(
            f"Calibration metadata file not found: {path}",
            safe_message="Configured reranker calibration file does not exist.",
        )
    try:
        metadata = CalibrationMetadata.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise ConfigurationError(
            f"Invalid calibration metadata file: {exc}",
            safe_message="Configured reranker calibration file is invalid.",
        ) from exc
    if metadata.reranker_model != expected_model:
        raise ConfigurationError(
            f"Calibration metadata is for model {metadata.reranker_model!r}, "
            f"not active model {expected_model!r}.",
            safe_message="Reranker calibration file does not match the active reranker model.",
        )
    return metadata


class EvidenceAssessor:
    """Assesses whether retrieved candidates justify answering, retrying, or abstaining.

    Follows ADR-004 and AGENTS.md rule 7:
    - Never hard-codes universal cross-encoder logit thresholds.
    - Uses a reranker threshold ONLY when backed by matching `CalibrationMetadata`.
    - Otherwise applies conservative term-overlap and score-availability checks.
    """

    def __init__(
        self,
        *,
        min_term_overlap: float = 0.35,
        calibration: CalibrationMetadata | None = None,
        allow_semantic_passthrough: bool = False,
    ) -> None:
        self._min_term_overlap = min_term_overlap
        self._calibration = calibration
        self._allow_semantic_passthrough = allow_semantic_passthrough

    @property
    def is_calibrated(self) -> bool:
        return self._calibration is not None

    def assess(
        self,
        query: str,
        results: Sequence[RetrievalResult],
        *,
        can_retry: bool = False,
    ) -> EvidenceAssessment:
        if not results:
            return EvidenceAssessment(
                is_sufficient=False,
                should_retry=can_retry,
                reason_category="no_candidates",
                quality_score=0.0,
                threshold_calibrated=self.is_calibrated,
                term_overlap=0.0,
                candidate_count=0,
            )

        q_terms = content_terms(query)
        combined_text = " ".join(r.chunk.text for r in results[:3])
        c_terms = content_terms(combined_text)
        term_overlap = (len(q_terms & c_terms) / len(q_terms)) if q_terms else 0.0

        top = results[0]
        top_reranker = top.reranker_score
        top_dense = max((r.dense_score for r in results if r.dense_score is not None), default=None)
        top_sparse = max(
            (r.sparse_score for r in results if r.sparse_score is not None), default=None
        )

        # Calibrated path: only active when backed by explicit CalibrationMetadata.
        if self._calibration is not None and top_reranker is not None:
            is_sufficient = top_reranker >= self._calibration.threshold and (
                term_overlap >= min(0.05, self._min_term_overlap) or not q_terms
            )
            reason = (
                "calibrated_threshold_met" if is_sufficient else "below_calibrated_threshold"
            )
            quality_score = float(top_reranker) + 0.1 * term_overlap
            return EvidenceAssessment(
                is_sufficient=is_sufficient,
                should_retry=(not is_sufficient) and can_retry,
                reason_category=reason,
                quality_score=round(quality_score, 6),
                threshold_calibrated=True,
                term_overlap=round(term_overlap, 4),
                candidate_count=len(results),
                top_reranker_score=top_reranker,
                top_dense_score=top_dense,
                top_sparse_score=top_sparse,
            )

        # Conservative uncalibrated path: rely on lexical coverage + sparse/dense presence.
        has_sparse_match = top_sparse is not None and top_sparse > 0.0
        # For strong semantic matches without exact lexical overlap, require non-trivial dense score
        # only as a secondary signal alongside at least partial overlap when query has >= 2 terms.
        if not q_terms:
            is_sufficient = True
            reason = "no_content_terms_available"
        elif term_overlap >= self._min_term_overlap:
            is_sufficient = True
            reason = "conservative_overlap_met"
        elif has_sparse_match and len(q_terms) <= 2:
            is_sufficient = True
            reason = "sparse_short_query_match"
        elif self._allow_semantic_passthrough and top_dense is not None and top_dense > 0.0:
            # When real neural embeddings AND a live grounded LLM are active, do not
            # drop valid paraphrases/synonyms on zero lexical overlap — let the grounded
            # LLM verify evidence and abstain if unsupported.
            is_sufficient = True
            reason = "semantic_passthrough"
        else:
            is_sufficient = False
            reason = "weak_lexical_coverage"

        # Quality score used strictly for comparing retry candidates against initial candidates.
        fused_component = top.fused_score or 0.0
        quality_score = round(term_overlap + 0.5 * fused_component, 6)
        return EvidenceAssessment(
            is_sufficient=is_sufficient,
            should_retry=(not is_sufficient) and can_retry,
            reason_category=reason,
            quality_score=quality_score,
            threshold_calibrated=False,
            term_overlap=round(term_overlap, 4),
            candidate_count=len(results),
            top_reranker_score=top_reranker,
            top_dense_score=top_dense,
            top_sparse_score=top_sparse,
        )

    @staticmethod
    def is_better(candidate: EvidenceAssessment, baseline: EvidenceAssessment) -> bool:
        """Compare two candidate-set assessments so worse retries never overwrite better ones."""
        if candidate.is_sufficient and not baseline.is_sufficient:
            return True
        if baseline.is_sufficient and not candidate.is_sufficient:
            return False
        if candidate.quality_score != baseline.quality_score:
            return candidate.quality_score > baseline.quality_score
        return candidate.term_overlap > baseline.term_overlap

"""Unit tests for Phase 1 settings, domain models, errors, and protocols."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError as PydanticValidationError

from rag_assistant.config import AppSettings, load_settings
from rag_assistant.domain import (
    AgentResponse,
    AgentResponseStatus,
    ChunkRecord,
    ConfigurationError,
    DocumentRecord,
    GroundedAnswerDraft,
    IngestionStatus,
    RetrievalResult,
    RouteAction,
    RouteDecision,
    SourceCitation,
    TraceEvent,
)


@pytest.mark.unit
def test_default_settings_safe_and_local_first() -> None:
    settings = load_settings(_env_file=None)
    assert settings.compute_device == "cpu"
    assert settings.log_redact_content is True
    assert settings.persist_sessions is False
    assert settings.calibrated_reranker_threshold is None
    assert settings.max_query_retries == 1
    assert settings.chunk_overlap_tokens < settings.chunk_size_tokens
    assert settings.final_top_k <= settings.rerank_top_k
    assert len(settings.index_config_fingerprint()) == 32


@pytest.mark.unit
def test_settings_reject_overlap_gte_chunk_size() -> None:
    with pytest.raises(ConfigurationError):
        load_settings(_env_file=None, chunk_size_tokens=128, chunk_overlap_tokens=128)


@pytest.mark.unit
def test_settings_reject_final_top_k_gt_rerank_top_k() -> None:
    with pytest.raises(ConfigurationError):
        load_settings(_env_file=None, rerank_top_k=3, final_top_k=5)


@pytest.mark.unit
def test_settings_reject_uncalibrated_reranker_threshold() -> None:
    with pytest.raises(ConfigurationError):
        load_settings(_env_file=None, calibrated_reranker_threshold=-2.5)


@pytest.mark.unit
def test_settings_accept_calibrated_threshold_with_metadata_path(tmp_path: Path) -> None:
    cal_file = tmp_path / "cal.json"
    cal_file.write_text("{}", encoding="utf-8")
    settings = load_settings(
        _env_file=None,
        calibrated_reranker_threshold=0.25,
        calibration_metadata_path=cal_file,
    )
    assert settings.calibrated_reranker_threshold == 0.25


@pytest.mark.unit
def test_settings_reject_invalid_ollama_url() -> None:
    with pytest.raises(ConfigurationError):
        load_settings(_env_file=None, ollama_base_url="ftp://localhost:11434")


@pytest.mark.unit
def test_index_config_fingerprint_changes_on_chunk_or_model_change() -> None:
    a = AppSettings(_env_file=None)
    b = AppSettings(_env_file=None, chunk_size_tokens=256)
    c = AppSettings(_env_file=None, embedding_model="different/model")
    assert a.index_config_fingerprint() == AppSettings(_env_file=None).index_config_fingerprint()
    assert a.index_config_fingerprint() != b.index_config_fingerprint()
    assert a.index_config_fingerprint() != c.index_config_fingerprint()


@pytest.mark.unit
def test_document_record_sanitizes_display_name() -> None:
    record = DocumentRecord(
        document_id="doc-1",
        display_name="../../evil\\name\x00.pdf",
        content_hash="a" * 64,
        mime_type="application/pdf",
        page_count=3,
        ingestion_status=IngestionStatus.EXTRACTED,
    )
    assert "/" not in record.display_name
    assert "\\" not in record.display_name
    assert "\x00" not in record.display_name


@pytest.mark.unit
def test_domain_models_forbid_extra_fields() -> None:
    with pytest.raises(PydanticValidationError):
        RouteDecision(action=RouteAction.SEARCH, unexpected="bad")  # type: ignore[call-arg]

    with pytest.raises(PydanticValidationError):
        GroundedAnswerDraft(answer="ok", extra_key=123)  # type: ignore[call-arg]


@pytest.mark.unit
def test_retrieval_result_and_agent_response_schemas() -> None:
    chunk = ChunkRecord(
        chunk_id="doc-1:p1:c0",
        document_id="doc-1",
        page_number=1,
        chunk_index=0,
        text="Revenue increased by 12% in Q4 2025.",
        token_count=9,
    )
    result = RetrievalResult(
        chunk=chunk,
        dense_rank=1,
        dense_score=0.88,
        sparse_rank=2,
        sparse_score=3.4,
        fused_score=0.032,
        reranker_score=1.7,
        retrieval_method="hybrid+rerank",
    )
    citation = SourceCitation(
        source_id="S1",
        document_id=chunk.document_id,
        display_name="report.pdf",
        page_number=1,
        chunk_id=chunk.chunk_id,
        quoted_support="Revenue increased by 12%",
    )
    response = AgentResponse(
        answer="Revenue rose 12% in Q4 2025 [S1].",
        citations=[citation],
        follow_ups=["What drove Q4 growth?"],
        status=AgentResponseStatus.ANSWERED,
        operational_trace=[TraceEvent(event_name="retrieval.complete", duration_ms=12.5)],
        latency_ms=42.0,
    )
    assert result.chunk.page_number == 1
    assert response.citations[0].source_id == "S1"
    assert response.follow_ups == ["What drove Q4 growth?"]


@pytest.mark.unit
def test_error_to_safe_dict_redacts_internal_details() -> None:
    err = ConfigurationError(
        "secret internal traceback detail",
        safe_message="Invalid configuration.",
        details={"raw_secret": "sk-1234567890abcdef1234"},
    )
    safe = err.to_safe_dict()
    assert safe == {
        "error_code": "configuration_error",
        "message": "Invalid configuration.",
        "retryable": False,
    }
    assert "raw_secret" not in str(safe)

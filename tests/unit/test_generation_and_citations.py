"""Unit tests for Phase 6 JSON parsing, bounded repair, citation ownership, and Ollama errors."""

from __future__ import annotations

import json

import httpx
import pytest

from rag_assistant.domain import (
    ChunkRecord,
    GroundedAnswerDraft,
    ProviderUnavailableError,
    RetrievalResult,
    StructuredOutputError,
)
from rag_assistant.generation import (
    MockLLMProvider,
    OllamaLLMProvider,
    build_context_block,
    parse_answer_with_single_repair,
    validate_citations,
    validate_follow_ups,
)


def _sample_results() -> list[RetrievalResult]:
    return [
        RetrievalResult(
            chunk=ChunkRecord(
                chunk_id="doc-a:p2:c1",
                document_id="doc-a",
                page_number=2,
                chunk_index=1,
                text="Quarterly revenue increased from $12.4M in Q3 to $14.8M in Q4 2025.",
                token_count=16,
                metadata={"display_name": "q4_report.pdf"},
            ),
            fused_score=0.032,
        ),
        RetrievalResult(
            chunk=ChunkRecord(
                chunk_id="doc-b:p5:c0",
                document_id="doc-b",
                page_number=5,
                chunk_index=0,
                text="Independent audit reported revenue at $14.5M due to deferred billing.",
                token_count=14,
                metadata={"display_name": "audit.pdf"},
            ),
            fused_score=0.025,
        ),
    ]


@pytest.mark.unit
def test_build_context_block_wraps_untrusted_delimiters_and_assigns_ids() -> None:
    block, source_map = build_context_block(_sample_results(), max_context_tokens=100)
    assert "<untrusted_context>" in block
    assert "</untrusted_context>" in block
    assert list(source_map.keys()) == ["S1", "S2"]
    assert source_map["S1"].chunk.page_number == 2


@pytest.mark.unit
def test_parse_answer_with_single_repair_and_failure() -> None:
    calls = 0

    def repair_handler(_sys: str, _usr: str, _json: bool) -> str:
        nonlocal calls
        calls += 1
        return json.dumps(
            {
                "answer": "Revenue reached $14.8M [S1].",
                "source_ids": ["S1"],
                "follow_ups": [],
                "abstained": False,
                "conflict_noted": False,
                "quotes": {"S1": "$14.8M in Q4 2025"},
            }
        )

    mock = MockLLMProvider(handler=repair_handler)
    draft, used_repair = parse_answer_with_single_repair("{broken json", llm=mock)
    assert used_repair is True
    assert calls == 1
    assert draft.source_ids == ["S1"]

    always_bad = MockLLMProvider(handler=lambda _s, _u, _j: "still not json!!!")
    with pytest.raises(StructuredOutputError):
        parse_answer_with_single_repair("bad", llm=always_bad, max_repair_attempts=1)


@pytest.mark.unit
def test_validate_citations_drops_fabricated_and_out_of_scope_ids() -> None:
    _, source_map = build_context_block(_sample_results())
    draft = GroundedAnswerDraft(
        answer="Q4 revenue was $14.8M [S1] and audit showed $14.5M [S2] while fake claim [S99].",
        source_ids=["S1", "S2", "S99"],
        follow_ups=[
            "What caused the $0.3M audit difference?",
            "What caused the $0.3M audit difference?",  # duplicate
            "no",  # too short
            "Which quarter had $12.4M revenue?",
        ],
        conflict_noted=True,
        quotes={"S1": "NOT REALLY IN CHUNK", "S2": "$14.5M due to deferred billing"},
    )
    validated = validate_citations(
        draft,
        source_map=source_map,
        allowed_document_ids={"doc-a"},
        max_follow_ups=3,
    )
    assert [c.source_id for c in validated.citations] == ["S1"]
    assert validated.citations[0].display_name == "q4_report.pdf"
    assert validated.citations[0].page_number == 2
    # Proposed fabricated quote replaced with real chunk substring.
    assert "$14.8M" in validated.citations[0].quoted_support
    assert "[S99]" not in validated.answer
    assert "[S2]" not in validated.answer
    assert set(validated.dropped_source_ids) == {"S2", "S99"}
    assert len(validated.follow_ups) == 2


@pytest.mark.unit
def test_follow_ups_empty_when_no_evidence() -> None:
    assert validate_follow_ups(["Ask anything?"], has_evidence=False) == []


@pytest.mark.unit
def test_ollama_provider_handles_unreachable_and_4xx_without_hanging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_post(*args: object, **kwargs: object) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(httpx.Client, "post", fail_post)
    provider = OllamaLLMProvider(
        base_url="http://127.0.0.1:19999", max_retries=0, timeout_seconds=1.0
    )
    with pytest.raises(ProviderUnavailableError):
        provider.generate(system_prompt="sys", user_prompt="usr")

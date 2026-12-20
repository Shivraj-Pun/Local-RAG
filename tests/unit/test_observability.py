"""Unit tests for redacted structured logging and operational trace collection."""

from __future__ import annotations

import json
import logging

import pytest

from rag_assistant.observability import TraceCollector, redact_value
from rag_assistant.observability.logging import JsonRedactingFormatter


@pytest.mark.unit
def test_redact_value_masks_secrets_and_content() -> None:
    assert redact_value("api_key", "super-secret") == "[REDACTED_SECRET]"
    assert redact_value("authorization", "Bearer abcdefghijklmnop") == "[REDACTED_SECRET]"
    assert redact_value("message", "key=sk-1234567890abcdef1234") == "key=[REDACTED_SECRET]"
    assert redact_value("query", "private question", redact_content=True).startswith(
        "[REDACTED_CONTENT"
    )
    assert redact_value("query", "public debug query", redact_content=False) == "public debug query"


@pytest.mark.unit
def test_json_redacting_formatter_outputs_safe_json() -> None:
    formatter = JsonRedactingFormatter(redact_content=True)
    record = logging.LogRecord(
        name="rag_assistant.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Retrieved passages",
        args=(),
        exc_info=None,
    )
    record.structured = {
        "query": "confidential patient data",
        "api_token": "tok_secret_value",
        "candidate_count": 5,
    }
    parsed = json.loads(formatter.format(record))
    assert parsed["fields"]["candidate_count"] == 5
    assert parsed["fields"]["api_token"] == "[REDACTED_SECRET]"  # noqa: S105
    assert "confidential patient data" not in json.dumps(parsed)


@pytest.mark.unit
def test_trace_collector_bounds_events_and_redacts_content() -> None:
    collector = TraceCollector(redact_content=True, max_events=3)
    with collector.stage("retrieval.dense", candidate_count=10) as attrs:
        attrs["query"] = "sensitive user query"
    collector.record("event.2", ok=True)
    collector.record("event.3", ok=True)
    collector.record("event.4", ok=True)  # dropped by bound

    events = collector.events
    assert len(events) == 3
    assert events[0].event_name == "retrieval.dense"
    assert events[0].duration_ms >= 0.0
    assert "sensitive user query" not in str(events[0].safe_attributes)
    assert collector.total_latency_ms >= 0.0

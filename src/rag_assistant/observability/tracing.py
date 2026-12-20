"""Operational Execution Trace collector (never records hidden chain-of-thought)."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from rag_assistant.domain.models import TraceEvent
from rag_assistant.observability.logging import redact_value

SafeAttrValue = str | int | float | bool | list[str] | None


def _coerce_safe_attrs(
    attributes: dict[str, Any], *, redact_content: bool = True
) -> dict[str, SafeAttrValue]:
    safe: dict[str, SafeAttrValue] = {}
    for key, value in attributes.items():
        cleaned = redact_value(key, value, redact_content=redact_content)
        if isinstance(cleaned, (str, int, float, bool)) or cleaned is None:
            safe[key] = cleaned
        elif isinstance(cleaned, list):
            safe[key] = [str(item) for item in cleaned[:30]]
        else:
            safe[key] = str(cleaned)[:200]
    return safe


class TraceCollector:
    """Collects bounded, privacy-safe operational trace events for one request."""

    def __init__(self, *, redact_content: bool = True, max_events: int = 50) -> None:
        self._redact_content = redact_content
        self._max_events = max_events
        self._events: list[TraceEvent] = []
        self._started_at = time.perf_counter()

    def record(
        self,
        event_name: str,
        *,
        duration_ms: float = 0.0,
        **attributes: Any,
    ) -> None:
        if len(self._events) >= self._max_events:
            return
        self._events.append(
            TraceEvent(
                event_name=event_name[:100],
                duration_ms=round(max(0.0, duration_ms), 3),
                safe_attributes=_coerce_safe_attrs(
                    attributes, redact_content=self._redact_content
                ),
            )
        )

    @contextmanager
    def stage(self, event_name: str, **initial_attributes: Any) -> Iterator[dict[str, Any]]:
        attrs: dict[str, Any] = dict(initial_attributes)
        t0 = time.perf_counter()
        try:
            yield attrs
        finally:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.record(event_name, duration_ms=elapsed_ms, **attrs)

    @property
    def events(self) -> list[TraceEvent]:
        return list(self._events)

    @property
    def total_latency_ms(self) -> float:
        return round((time.perf_counter() - self._started_at) * 1000.0, 3)

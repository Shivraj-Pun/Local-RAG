"""Structured logging with secret and document-content redaction enabled by default."""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime
from typing import Any

_SENSITIVE_KEY_SUBSTRINGS = (
    "api_key",
    "secret",
    "token",
    "password",
    "authorization",
    "cookie",
    "credential",
)
_CONTENT_KEYS = frozenset(
    {"query", "raw_query", "rewritten_query", "answer", "text", "passage", "chunk_text", "prompt"}
)
_SECRET_VALUE_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9]{16,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._\-]{12,}", re.IGNORECASE),
)


def redact_value(key: str, value: Any, *, redact_content: bool = True) -> Any:
    """Redact sensitive keys, bearer/API tokens, and optionally document/query text."""
    lowered = key.lower()
    if any(part in lowered for part in _SENSITIVE_KEY_SUBSTRINGS):
        return "[REDACTED_SECRET]"
    if redact_content and lowered in _CONTENT_KEYS:
        length = len(str(value)) if value is not None else 0
        return f"[REDACTED_CONTENT len={length}]"
    if isinstance(value, str):
        sanitized = value
        for pattern in _SECRET_VALUE_PATTERNS:
            sanitized = pattern.sub("[REDACTED_SECRET]", sanitized)
        return sanitized
    if isinstance(value, dict):
        return {
            str(k): redact_value(str(k), v, redact_content=redact_content) for k, v in value.items()
        }
    if isinstance(value, list):
        return [redact_value(key, item, redact_content=redact_content) for item in value]
    return value


class JsonRedactingFormatter(logging.Formatter):
    """Formats log records as single-line JSON with safe redaction."""

    def __init__(self, *, redact_content: bool = True) -> None:
        super().__init__()
        self.redact_content = redact_content

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_value("message", record.getMessage(), redact_content=False),
        }
        extra_fields = getattr(record, "structured", None)
        if isinstance(extra_fields, dict):
            payload["fields"] = redact_value(
                "fields", extra_fields, redact_content=self.redact_content
            )
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_logging(*, level: str = "INFO", redact_content: bool = True) -> logging.Logger:
    """Configure root package logger idempotently."""
    logger = logging.getLogger("rag_assistant")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not logger.handlers:
        new_handler = logging.StreamHandler()
        new_handler.setFormatter(JsonRedactingFormatter(redact_content=redact_content))
        logger.addHandler(new_handler)
    else:
        for existing_handler in logger.handlers:
            existing_handler.setFormatter(JsonRedactingFormatter(redact_content=redact_content))
    logger.propagate = False
    return logger


def log_event(
    logger: logging.Logger,
    level: int,
    message: str,
    **fields: Any,
) -> None:
    """Emit a structured log record safely."""
    logger.log(level, message, extra={"structured": fields})

"""Strict JSON output parsing with at most one bounded repair attempt."""

from __future__ import annotations

import json
import re
from typing import TypeVar

from pydantic import BaseModel
from pydantic import ValidationError as PydanticValidationError

from rag_assistant.domain.errors import StructuredOutputError
from rag_assistant.domain.models import GroundedAnswerDraft
from rag_assistant.domain.protocols import LLMProvider
from rag_assistant.generation.prompts import JSON_REPAIR_SYSTEM_PROMPT, build_json_repair_prompt

T = TypeVar("T", bound=BaseModel)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def extract_json_object(raw_text: str) -> str:
    """Extract a JSON object string from raw LLM output (handles optional code fences)."""
    stripped = raw_text.strip()
    fence = _CODE_FENCE_RE.search(stripped)
    if fence:
        return fence.group(1).strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        return stripped[start : end + 1]
    return stripped


def parse_strict_json(raw_text: str, schema: type[T]) -> T:
    """Parse and validate JSON text strictly against ``schema``."""
    candidate = extract_json_object(raw_text)
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise StructuredOutputError(
            f"Malformed JSON output: {exc}",
            safe_message="The language model returned an improperly formatted response.",
        ) from exc
    if not isinstance(parsed, dict):
        raise StructuredOutputError(
            f"Expected JSON object, got {type(parsed).__name__}.",
            safe_message="The language model returned an unexpected response structure.",
        )
    try:
        return schema.model_validate(parsed)
    except PydanticValidationError as exc:
        raise StructuredOutputError(
            f"JSON schema validation failed: {exc}",
            safe_message="The language model output did not match the required response schema.",
        ) from exc


def parse_answer_with_single_repair(
    raw_text: str,
    *,
    llm: LLMProvider,
    max_repair_attempts: int = 1,
) -> tuple[GroundedAnswerDraft, bool]:
    """Parse ``GroundedAnswerDraft`` with at most ``max_repair_attempts`` bounded repairs.

    Returns ``(validated_draft, repair_used)``. Never returns raw invalid JSON.
    """
    try:
        return parse_strict_json(raw_text, GroundedAnswerDraft), False
    except StructuredOutputError as first_err:
        if max_repair_attempts <= 0:
            raise
        repair_prompt = build_json_repair_prompt(
            invalid_output=raw_text,
            error_summary=first_err.message[:300],
        )
        repaired_raw = llm.generate(
            system_prompt=JSON_REPAIR_SYSTEM_PROMPT,
            user_prompt=repair_prompt,
            json_mode=True,
            temperature=0.0,
            max_tokens=1024,
        )
        return parse_strict_json(repaired_raw, GroundedAnswerDraft), True

"""Grounded generation, prompt construction, JSON parsing, citations, and LLM adapters."""

from rag_assistant.generation.citations import (
    ValidatedGeneration,
    validate_citations,
    validate_follow_ups,
)
from rag_assistant.generation.llm import MockLLMProvider, OllamaLLMProvider
from rag_assistant.generation.parser import (
    extract_json_object,
    parse_answer_with_single_repair,
    parse_strict_json,
)
from rag_assistant.generation.prompts import (
    GROUNDED_ANSWER_SYSTEM_PROMPT,
    build_context_block,
    build_generation_user_prompt,
)

__all__ = [
    "GROUNDED_ANSWER_SYSTEM_PROMPT",
    "MockLLMProvider",
    "OllamaLLMProvider",
    "ValidatedGeneration",
    "build_context_block",
    "build_generation_user_prompt",
    "extract_json_object",
    "parse_answer_with_single_repair",
    "parse_strict_json",
    "validate_citations",
    "validate_follow_ups",
]

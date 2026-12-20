"""Application-owned citation and follow-up validation."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from rag_assistant.domain.models import GroundedAnswerDraft, RetrievalResult, SourceCitation

_INLINE_TAG_RE = re.compile(r"\[(S\d+)\]")
_GROUPED_TAG_RE = re.compile(r"\[(S\d+(?:\s*,\s*S\d+)+)\]")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_inline_citations(text: str) -> str:
    """Expand grouped tags like ``[S1, S2]`` into ``[S1] [S2]`` consistently."""

    def _expand(match: re.Match[str]) -> str:
        ids = [part.strip().upper() for part in match.group(1).split(",")]
        return " ".join(f"[{sid}]" for sid in ids if sid)

    return _GROUPED_TAG_RE.sub(_expand, text)


@dataclass(frozen=True)
class ValidatedGeneration:
    """Validated answer text, trusted citations, bounded follow-ups, and warnings."""

    answer: str
    citations: list[SourceCitation]
    follow_ups: list[str]
    dropped_source_ids: list[str]
    warnings: list[str]


def _short_exact_excerpt(chunk_text: str, proposed_quote: str | None, *, max_len: int = 240) -> str:
    """Ensure ``quoted_support`` is always a real substring from the retrieved chunk."""
    normalized_chunk = _WHITESPACE_RE.sub(" ", chunk_text).strip()
    if proposed_quote:
        cleaned_quote = _WHITESPACE_RE.sub(" ", proposed_quote).strip().strip('"')
        if cleaned_quote and cleaned_quote.lower() in normalized_chunk.lower():
            return cleaned_quote[:max_len]
    return normalized_chunk[:max_len]


def validate_follow_ups(
    follow_ups: Sequence[str],
    *,
    has_evidence: bool,
    max_follow_ups: int = 3,
) -> list[str]:
    """Validate 0..max_follow_ups short, unique, non-empty suggestions."""
    if not has_evidence or max_follow_ups <= 0:
        return []
    validated: list[str] = []
    seen: set[str] = set()
    for item in follow_ups:
        cleaned = _WHITESPACE_RE.sub(" ", item).strip()
        if len(cleaned) < 5 or len(cleaned) > 140:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        validated.append(cleaned)
        if len(validated) >= max_follow_ups:
            break
    return validated


def validate_citations(
    draft: GroundedAnswerDraft,
    *,
    source_map: Mapping[str, RetrievalResult],
    allowed_document_ids: set[str] | None = None,
    max_follow_ups: int = 3,
) -> ValidatedGeneration:
    """Validate model-proposed source IDs against application-owned retrieval context.

    - Drops unknown or out-of-scope source IDs.
    - Removes dangling ``[S#]`` tags from the answer text.
    - Constructs ``SourceCitation`` objects exclusively from trusted chunk/document metadata.
    """
    normalized_answer = normalize_inline_citations(draft.answer)
    proposed_ids: list[str] = []
    seen_proposed: set[str] = set()
    for sid in draft.source_ids:
        norm = sid.strip().upper()
        if norm and norm not in seen_proposed:
            seen_proposed.add(norm)
            proposed_ids.append(norm)
    for inline in _INLINE_TAG_RE.findall(normalized_answer):
        norm = inline.upper()
        if norm not in seen_proposed:
            seen_proposed.add(norm)
            proposed_ids.append(norm)

    valid_citations: list[SourceCitation] = []
    valid_id_set: set[str] = set()
    dropped_ids: list[str] = []
    warnings: list[str] = []

    for sid in proposed_ids:
        result = source_map.get(sid)
        if result is None:
            dropped_ids.append(sid)
            continue
        if (
            allowed_document_ids is not None
            and result.chunk.document_id not in allowed_document_ids
        ):
            dropped_ids.append(sid)
            continue
        valid_id_set.add(sid)
        display_name = str(result.chunk.metadata.get("display_name", result.chunk.document_id))
        proposed_quote = draft.quotes.get(sid) or draft.quotes.get(sid.lower())
        valid_citations.append(
            SourceCitation(
                source_id=sid,
                document_id=result.chunk.document_id,
                display_name=display_name,
                page_number=result.chunk.page_number,
                chunk_id=result.chunk.chunk_id,
                quoted_support=_short_exact_excerpt(result.chunk.text, proposed_quote),
            )
        )

    if dropped_ids:
        warnings.append(
            f"Removed invalid or out-of-scope citation reference(s): {', '.join(dropped_ids)}"
        )

    def _filter_tag(match: re.Match[str]) -> str:
        tag_id = match.group(1).upper()
        return f"[{tag_id}]" if tag_id in valid_id_set else ""

    cleaned_answer = _INLINE_TAG_RE.sub(_filter_tag, normalized_answer)
    cleaned_answer = re.sub(r"[ \t]{2,}", " ", cleaned_answer).strip()

    follow_ups = validate_follow_ups(
        draft.follow_ups,
        has_evidence=bool(valid_citations) and not draft.abstained,
        max_follow_ups=max_follow_ups,
    )
    return ValidatedGeneration(
        answer=cleaned_answer,
        citations=valid_citations,
        follow_ups=follow_ups,
        dropped_source_ids=dropped_ids,
        warnings=warnings,
    )

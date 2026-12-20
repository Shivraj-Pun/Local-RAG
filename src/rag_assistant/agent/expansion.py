"""Bounded query expansion helpers for adaptive retrieval recovery."""

from __future__ import annotations

import re

from rag_assistant.indexing.tokenization import content_terms

_QUESTION_PREFIX_RE = re.compile(
    r"^\s*(?:can\s+you\s+|could\s+you\s+|please\s+|what\s+is\s+|what\s+are\s+|"
    r"what\s+was\s+|what\s+were\s+|how\s+does\s+|how\s+did\s+|tell\s+me\s+about\s+|"
    r"explain\s+|find\s+)",
    re.IGNORECASE,
)

# Small conservative synonym table strictly for query-expansion recovery retries.
_CONSERVATIVE_SYNONYMS: dict[str, tuple[str, ...]] = {
    "revenue": ("sales", "income"),
    "latency": ("response", "time", "ms"),
    "uptime": ("availability", "reliability"),
    "security": ("controls", "protection"),
    "cost": ("expense", "budget"),
    "error": ("failure", "fault"),
    "growth": ("increase", "change"),
    "limit": ("maximum", "budget"),
}


def build_expanded_query(original_query: str, *, attempt_index: int) -> str | None:
    """Return a bounded expanded query for retry ``attempt_index`` (0-based), or None."""
    cleaned = original_query.strip()
    if not cleaned:
        return None
    stripped = _QUESTION_PREFIX_RE.sub("", cleaned).strip(" ?!.")
    terms = sorted(content_terms(stripped))
    if not terms:
        return None

    if attempt_index == 0:
        # First retry: add concise technical synonyms for known terms if available,
        # otherwise distill down to focused content terms (removes question boilerplate).
        extras: list[str] = []
        for term in terms:
            for syn in _CONSERVATIVE_SYNONYMS.get(term, ()):
                if syn not in terms and syn not in extras:
                    extras.append(syn)
                    if len(extras) >= 4:
                        break
            if len(extras) >= 4:
                break
        if extras:
            return f"{stripped} {' '.join(extras)}"[:500]
        if stripped.lower() != cleaned.lower() and stripped:
            return stripped[:500]
        return None

    if attempt_index == 1:
        # Second retry (if explicitly enabled): core content keywords only.
        compact = " ".join(terms[:8])
        if compact and compact.lower() != cleaned.lower():
            return compact[:500]
    return None

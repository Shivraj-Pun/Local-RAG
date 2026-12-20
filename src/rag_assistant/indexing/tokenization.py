"""Technical-friendly tokenization and token-count estimation."""

from __future__ import annotations

import re

# Matches:
# - hyphenated identifiers / versions / codes (e.g., iso-27001, gpt-4o, q4-2025, s1-cache)
# - decimal/currency/percent numbers (e.g., 99.4%, 12.5, 2025)
# - alphanumeric words/acronyms (e.g., rag, bm25, v2, rrf)
_TECH_TOKEN_RE = re.compile(
    r"[a-z0-9]+(?:[-_/][a-z0-9]+)+|\d+(?:\.\d+)?%?|[a-z0-9]+",
    re.IGNORECASE,
)

# Common minimal stopwords (articles, prepositions, interrogatives, auxiliaries).
# Keeps negations ("no", "not", "never"), numbers, acronyms, and domain terms intact.
_BASIC_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "according",
        "also",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "give",
        "had",
        "has",
        "have",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "our",
        "please",
        "shall",
        "should",
        "show",
        "tell",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "they",
        "this",
        "to",
        "versus",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "would",
        "your",
    }
)


def tokenize_technical(text: str, *, include_subtokens: bool = True) -> list[str]:
    """Tokenize text preserving acronyms, identifiers, numbers, and hyphenated terms.

    When ``include_subtokens`` is true, a compound token like ``iso-27001`` emits both
    the compound form and its components (``iso``, ``27001``) to improve recall on both
    exact identifier queries and partial matches.
    """
    if not text:
        return []
    tokens: list[str] = []
    for match in _TECH_TOKEN_RE.finditer(text.lower()):
        tok = match.group(0)
        tokens.append(tok)
        if include_subtokens and any(sep in tok for sep in ("-", "_", "/")):
            for part in re.split(r"[-_/]+", tok):
                if part:
                    tokens.append(part)
    return tokens


def content_terms(text: str) -> set[str]:
    """Extract lowercase content terms excluding basic articles/prepositions."""
    return {
        tok
        for tok in tokenize_technical(text, include_subtokens=True)
        if tok not in _BASIC_STOPWORDS
    }


def estimate_token_count(text: str, *, approx_chars_per_token: int = 4) -> int:
    """Fast deterministic token budget estimate (minimum 1 for non-empty text)."""
    stripped = text.strip()
    if not stripped:
        return 0
    char_est = (len(stripped) + approx_chars_per_token - 1) // approx_chars_per_token
    word_est = len(stripped.split())
    return max(1, max(char_est, word_est))

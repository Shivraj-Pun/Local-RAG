"""Validated conversational routing and deterministic context-aware query rewriting."""

from __future__ import annotations

import re
from collections.abc import Sequence

from rag_assistant.domain.errors import ProviderUnavailableError, StructuredOutputError
from rag_assistant.domain.models import ConversationMessage, RouteAction, RouteDecision
from rag_assistant.domain.protocols import LLMProvider
from rag_assistant.generation.parser import parse_strict_json
from rag_assistant.indexing.tokenization import content_terms

_GREETING_RE = re.compile(
    r"^\s*(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|thanks|thank\s+you|bye|goodbye)"
    r"(?:\s+(?:there|assistant|bot|all|everyone))?[!.?,\s]*$",
    re.IGNORECASE,
)
_HELP_RE = re.compile(
    r"^\s*(?:what\s+can\s+you\s+do|how\s+do(?:es)?\s+(?:this|you)\s+work|help|"
    r"who\s+are\s+you|what\s+are\s+you)[?.!\s]*$",
    re.IGNORECASE,
)
_PRONOUN_RE = re.compile(
    r"\b(?:it|its|that|this|those|these|they|them|their|same|previous|earlier|above)\b",
    re.IGNORECASE,
)
_AMBIGUOUS_SINGLE_RE = re.compile(
    r"^\s*(?:compare|explain|summarize|tell\s+me\s+more|show\s+details|what\s+about\s+it|"
    r"why\s+did\s+it\s+change|what\s+is\s+the\s+value|which\s+one|that\s+figure|"
    r"the\s+report|the\s+previous\s+report)[?.!\s]*$",
    re.IGNORECASE,
)
_OVERVIEW_QUERY_RE = re.compile(
    r"\b(?:topics?|overview|gist|table\s+of\s+contents|outline|main\s+concepts?|"
    r"key\s+concepts?|what\s+(?:should\s+i|to)\s+(?:study|revise|learn)|"
    r"walk\s+me\s+through|"
    r"(?:summarize|summary\s+of)\s+(?:the\s+|all\s+|my\s+|these\s+)?"
    r"(?:uploaded\s+|indexed\s+|attached\s+)?(?:files?|documents?|pdfs?|data|corpus|part\s*\d+)|"
    r"what\s+(?:is|are)\s+in\s+(?:the\s+|these\s+|all\s+|my\s+)?"
    r"(?:uploaded\s+|indexed\s+|attached\s+)?(?:files?|documents?|pdfs?|data|corpus|part\s*\d+)|"
    r"all\s+(?:topics?|sections?|chapters?|questions?)\s+(?:in|covered|included))\b",
    re.IGNORECASE,
)


def is_overview_query(query: str) -> bool:
    """Return True for broad corpus-overview/topic-listing meta queries.

    These queries refer to the collection as a whole (e.g., 'what topics are in the files?')
    and intentionally lack specific lexical terms from individual chunks.
    """
    return bool(_OVERVIEW_QUERY_RE.search(query.strip()))


def is_greeting_or_help(query: str) -> bool:
    """Return True only for obvious greetings or product-help questions."""
    stripped = query.strip()
    return bool(_GREETING_RE.match(stripped) or _HELP_RE.match(stripped))


def _extract_anchor_terms(
    history: Sequence[ConversationMessage],
    *,
    max_terms: int = 6,
) -> list[str]:
    """Extract key recent topic terms from bounded prior user turns."""
    # Prefer the most recent prior user question(s) so entity context stays precise.
    user_turns = [m.content for m in reversed(history) if m.role == "user"]
    anchors: list[str] = []
    seen: set[str] = set()
    generic = {
        "what",
        "which",
        "where",
        "when",
        "how",
        "why",
        "tell",
        "show",
        "give",
        "list",
        "compare",
        "explain",
        "summarize",
        "describe",
        "did",
        "does",
        "about",
        "more",
        "much",
        "many",
        "report",
        "document",
        "page",
        "figure",
        "number",
        "value",
    }
    for turn in user_turns[:2]:
        for term in content_terms(turn):
            if len(term) < 2 or term in generic or term in seen:
                continue
            seen.add(term)
            anchors.append(term)
            if len(anchors) >= max_terms:
                return anchors
    return anchors


def rewrite_followup_query(
    query: str,
    history: Sequence[ConversationMessage],
) -> tuple[str, bool]:
    """Resolve elliptical follow-up references using bounded prior history.

    Returns ``(standalone_query, was_rewritten)``. Never invents facts.
    """
    cleaned = query.strip()
    if not history or not cleaned:
        return cleaned, False
    has_pronoun = bool(_PRONOUN_RE.search(cleaned))
    is_short_followup = len(cleaned.split()) <= 5 and not cleaned.lower().startswith("who ")
    if not (has_pronoun or is_short_followup):
        return cleaned, False

    anchors = _extract_anchor_terms(history, max_terms=5)
    existing_terms = content_terms(cleaned)
    missing_anchors = [t for t in anchors if t not in existing_terms]
    if not missing_anchors:
        return cleaned, False

    rewritten = f"{cleaned} ({' '.join(missing_anchors)})"
    return rewritten[:500], True


class DeterministicRouter:
    """Strict, deterministic router for chat / clarify / search decisions."""

    def route(
        self,
        query: str,
        *,
        history: Sequence[ConversationMessage] = (),
        available_document_count: int = 0,
        document_scope: Sequence[str] | None = None,
    ) -> RouteDecision:
        cleaned = query.strip()
        if not cleaned:
            return RouteDecision(
                action=RouteAction.CLARIFY,
                clarification_question="Please enter a question about your uploaded documents.",
                reason_category="empty_query",
            )

        if is_greeting_or_help(cleaned):
            return RouteDecision(
                action=RouteAction.CHAT,
                reason_category="greeting_or_help",
            )

        has_history = any(m.role == "user" for m in history)
        # Ambiguous standalone prompt with no resolvable referent in history.
        if _AMBIGUOUS_SINGLE_RE.match(cleaned) and not has_history:
            if available_document_count > 1 and not document_scope:
                question = (
                    "Which document, metric, or topic would you like me to check?"
                )
            else:
                question = (
                    "Could you clarify which specific metric, section, or figure "
                    "you are asking about?"
                )
            return RouteDecision(
                action=RouteAction.CLARIFY,
                clarification_question=question,
                reason_category="ambiguous_referent_no_history",
            )

        # Multi-document comparison request without specifying scope or topics.
        lower = cleaned.lower()
        if (
            lower in {"compare them", "compare the reports", "compare documents", "compare both"}
            and available_document_count > 1
            and not has_history
        ):
            return RouteDecision(
                action=RouteAction.CLARIFY,
                clarification_question=(
                    "Which documents and specific metrics or dimensions would you like to compare?"
                ),
                reason_category="ambiguous_comparison",
            )

        rewritten, was_rewritten = rewrite_followup_query(cleaned, history)
        return RouteDecision(
            action=RouteAction.SEARCH,
            rewritten_query=rewritten if was_rewritten else cleaned,
            reason_category="followup_rewritten" if was_rewritten else "direct_search",
            is_overview=is_overview_query(cleaned),
        )


_LLM_ROUTER_SYSTEM_PROMPT = """You are a query router and rewriter for a local PDF RAG assistant.
Given the latest message, recent history, and document count, return ONLY valid JSON:
{
  "action": "chat" | "clarify" | "search",
  "rewritten_query": "standalone search query resolving pronouns/typos without inventing facts",
  "clarification_question": null,
  "reason_category": "short_snake_case_label",
  "is_overview": false
}
Rules:
- Use "chat" ONLY for pure greetings, thanks, or questions about how the app works.
- Use "clarify" ONLY when the query is genuinely unresolvable even with history (e.g. bare
  "compare them").
- Use "search" for ALL document-related questions, including informal/typo-heavy phrasing,
  paraphrases, specific problem/section lookups, comparisons, and broad summaries.
- Set "is_overview": true whenever the user asks about the whole collection, main concepts, themes,
  topics, gist, outline, study guide, revision list, summary, or list of sections/questions across
  the uploaded documents (examples: "walk me through what to study", "give me the gist of part 2",
  "list the DSA topics", "summarize the PDFs").
- Do NOT answer the factual question. Output ONLY JSON with those exact 5 keys."""


class LLMRouter:
    """Natural-language LLM router/rewriter with deterministic safe fallback (FR-03, FR-04)."""

    def __init__(
        self,
        *,
        llm: LLMProvider,
        fallback: DeterministicRouter | None = None,
    ) -> None:
        self._llm = llm
        self._fallback = fallback or DeterministicRouter()

    def route(
        self,
        query: str,
        *,
        history: Sequence[ConversationMessage] = (),
        available_document_count: int = 0,
        document_scope: Sequence[str] | None = None,
    ) -> RouteDecision:
        cleaned = query.strip()
        if not cleaned or is_greeting_or_help(cleaned):
            # Keep trivial empty/greeting checks instant with zero LLM overhead.
            return self._fallback.route(
                query,
                history=history,
                available_document_count=available_document_count,
                document_scope=document_scope,
            )

        history_lines = "\n".join(
            f"{m.role}: {m.content[:240]}" for m in history[-4:]
        ) or "(none)"
        user_prompt = (
            f"Indexed document count: {available_document_count}\n"
            f"Document scope restricted: {bool(document_scope)}\n"
            f"Recent history:\n{history_lines}\n\n"
            f"Latest user message: {cleaned}\n\n"
            "Return ONLY valid JSON."
        )
        try:
            raw = self._llm.generate(
                system_prompt=_LLM_ROUTER_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                json_mode=True,
                temperature=0.0,
                max_tokens=200,
            )
            decision = parse_strict_json(raw, RouteDecision)
        except (ProviderUnavailableError, StructuredOutputError):
            return self._fallback.route(
                query,
                history=history,
                available_document_count=available_document_count,
                document_scope=document_scope,
            )

        # Ensure search always carries a non-empty query; preserve overview fallback check.
        if decision.action == RouteAction.SEARCH:
            rewritten = (decision.rewritten_query or cleaned).strip()[:500]
            is_ov = decision.is_overview or is_overview_query(cleaned)
            return decision.model_copy(
                update={
                    "rewritten_query": rewritten,
                    "is_overview": is_ov,
                    "reason_category": decision.reason_category or "llm_routed",
                }
            )
        if decision.action == RouteAction.CLARIFY and not decision.clarification_question:
            return self._fallback.route(
                query,
                history=history,
                available_document_count=available_document_count,
                document_scope=document_scope,
            )
        return decision

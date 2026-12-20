"""Unit tests for Phase 5 session isolation, routing, query rewriting, and bounded recovery."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_assistant.agent import (
    DeterministicRouter,
    LLMRouter,
    RAGAgent,
    build_expanded_query,
    rewrite_followup_query,
)
from rag_assistant.agent.router import is_overview_query
from rag_assistant.domain import (
    AgentResponseStatus,
    ConversationMessage,
    DocumentRecord,
    ExtractedPage,
    IngestionStatus,
    PageDiagnostics,
    RetrievalResult,
    RouteAction,
    SessionError,
)
from rag_assistant.generation import MockLLMProvider
from rag_assistant.indexing import Chunker, DeterministicHashEmbedder, IndexStore
from rag_assistant.retrieval import EvidenceAssessor, HybridRetriever, MockLexicalReranker
from rag_assistant.sessions import SessionManager


def _build_agent(tmp_path: Path, *, max_retries: int = 1) -> tuple[RAGAgent, SessionManager]:
    embedder = DeterministicHashEmbedder(dimension=128)
    chunker = Chunker(chunk_size_tokens=128, chunk_overlap_tokens=16)
    doc = DocumentRecord(
        document_id="doc-helios",
        display_name="helios_q4.pdf",
        content_hash="h" * 64,
        mime_type="application/pdf",
        page_count=2,
        ingestion_status=IngestionStatus.EXTRACTED,
    )
    pages = [
        ExtractedPage(
            page_number=1,
            text="Project Helios achieved 99.4% uptime and 42 ms latency in Q4 2025.",
            diagnostics=PageDiagnostics(page_number=1, char_count=65, word_count=12),
        ),
        ExtractedPage(
            page_number=2,
            text="Revenue reached $14.8M in Q4 2025, up from $12.4M in Q3 2025.",
            diagnostics=PageDiagnostics(page_number=2, char_count=61, word_count=12),
        ),
    ]
    store = IndexStore(
        indexes_dir=tmp_path / "indexes",
        embedder=embedder,
        chunk_size_tokens=128,
        chunk_overlap_tokens=16,
        config_fingerprint="fp-agent-test",
    )
    store.upsert_documents(
        document_chunks={"doc-helios": chunker.chunk_document(doc, pages)},
        document_hashes={"doc-helios": doc.content_hash},
    )
    sessions = SessionManager(
        sessions_dir=tmp_path / "sessions", max_turns=3, max_history_tokens=500, persist=True
    )
    agent = RAGAgent(
        retriever=HybridRetriever(
            index_store=store,
            embedder=embedder,
            reranker=MockLexicalReranker(),
            final_top_k=3,
        ),
        evidence_assessor=EvidenceAssessor(min_term_overlap=0.25),
        llm=MockLLMProvider(),
        session_manager=sessions,
        max_query_retries=max_retries,
    )
    return agent, sessions


@pytest.mark.unit
def test_router_greetings_ambiguity_and_followup_rewrite() -> None:
    router = DeterministicRouter()
    assert router.route("Hello!").action == RouteAction.CHAT
    assert router.route("What can you do?").action == RouteAction.CHAT

    amb = router.route("Compare them", available_document_count=2)
    assert amb.action == RouteAction.CLARIFY
    assert amb.clarification_question is not None

    history = [ConversationMessage(role="user", content="What was Helios uptime in Q4 2025?")]
    rewritten, changed = rewrite_followup_query("What about its latency?", history)
    assert changed is True
    assert "helios" in rewritten.lower()
    assert "2025" in rewritten


@pytest.mark.unit
def test_greeting_skips_retrieval_and_unanswerable_abstains(tmp_path: Path) -> None:
    agent, _ = _build_agent(tmp_path)

    chat = agent.answer("Hey there!", session_id="s-chat", available_document_count=1)
    assert chat.status == AgentResponseStatus.CHAT
    assert not any(e.event_name.startswith("retrieval.") for e in chat.operational_trace)

    miss = agent.answer(
        "What is the boiling point of liquid nitrogen on Mars?",
        session_id="s-miss",
        available_document_count=1,
    )
    assert miss.status == AgentResponseStatus.ABSTAINED
    assert miss.citations == []
    retry_events = [
        e for e in miss.operational_trace if e.event_name == "retrieval.retry_triggered"
    ]
    assert len(retry_events) <= 1


@pytest.mark.unit
def test_retry_expansion_is_bounded_and_multiturn_resolves_pronoun(tmp_path: Path) -> None:
    agent, _ = _build_agent(tmp_path, max_retries=2)
    first = agent.answer(
        "What was Helios uptime in Q4 2025?",
        session_id="s-multi",
        available_document_count=1,
    )
    assert first.status == AgentResponseStatus.ANSWERED
    assert first.citations

    followup = agent.answer(
        "What about its latency?",
        session_id="s-multi",
        available_document_count=1,
    )
    assert followup.status == AgentResponseStatus.ANSWERED
    assert any(e.event_name == "agent.query_rewrite" for e in followup.operational_trace)
    assert "42 ms" in followup.answer

    # Bounded retry check.
    expanded = build_expanded_query("What is the average revenue growth?", attempt_index=0)
    assert expanded is not None
    assert "sales" in expanded or "increase" in expanded
    assert build_expanded_query("What is the average revenue growth?", attempt_index=2) is None


@pytest.mark.unit
def test_session_manager_isolation_bounds_persistence_and_id_validation(tmp_path: Path) -> None:
    mgr = SessionManager(
        sessions_dir=tmp_path / "sessions", max_turns=2, max_history_tokens=500, persist=True
    )
    with pytest.raises(SessionError):
        mgr.get_session("../escape")

    mgr.append_message("alice", "user", "Turn 1")
    mgr.append_message("alice", "assistant", "Reply 1")
    mgr.append_message("alice", "user", "Turn 2")
    mgr.append_message("alice", "assistant", "Reply 2")
    mgr.append_message("alice", "user", "Turn 3")
    mgr.append_message("bob", "user", "Bob private turn")

    assert len(mgr.get_history("alice")) == 4  # max_turns=2 => 4 messages
    assert all("Bob" not in m.content for m in mgr.get_history("alice"))

    reloaded = SessionManager(
        sessions_dir=tmp_path / "sessions", max_turns=2, max_history_tokens=500, persist=True
    )
    assert any(m.content == "Turn 3" for m in reloaded.get_history("alice"))
    reloaded.reset_session("alice")
    assert reloaded.get_history("alice") == []
    assert reloaded.delete_session("bob") is True


@pytest.mark.unit
def test_overview_queries_sample_corpus_while_unanswerable_facts_abstain(tmp_path: Path) -> None:
    assert is_overview_query("What DSA topics are in the whole data sent") is True
    assert is_overview_query("topics in files/") is True
    assert is_overview_query("Summarize the uploaded documents") is True
    assert is_overview_query("What is the capital city of Iceland?") is False
    assert is_overview_query("What recipe produces sourdough pizza dough?") is False

    agent, _ = _build_agent(tmp_path)
    overview = agent.answer(
        "What topics are in these files?",
        session_id="s-overview",
        available_document_count=1,
    )
    assert overview.status == AgentResponseStatus.ANSWERED
    assert overview.citations
    assert any(e.event_name == "retrieval.overview_sample" for e in overview.operational_trace)


@pytest.mark.unit
def test_llm_router_parses_natural_language_and_falls_back_safely() -> None:
    good_llm = MockLLMProvider(
        handler=lambda _s, _u, _j: (
            '{"action": "search", "rewritten_query": "main concepts for coding interview", '
            '"clarification_question": null, "reason_category": "llm_overview", '
            '"is_overview": true}'
        )
    )
    router = LLMRouter(llm=good_llm)
    decision = router.route(
        "Walk me through what I should revise before my interview",
        available_document_count=3,
    )
    assert decision.action == RouteAction.SEARCH
    assert decision.is_overview is True
    assert decision.rewritten_query == "main concepts for coding interview"

    # Malformed LLM output falls back cleanly to DeterministicRouter.
    bad_llm = MockLLMProvider(handler=lambda _s, _u, _j: "{not valid json")
    fallback_decision = LLMRouter(llm=bad_llm).route("Hello!", available_document_count=3)
    assert fallback_decision.action == RouteAction.CHAT

    # Unreachable LLM falls back cleanly without crashing.
    offline_llm = MockLLMProvider(available=False)
    offline_decision = LLMRouter(llm=offline_llm).route(
        "What is the latency in Q4?", available_document_count=1
    )
    assert offline_decision.action == RouteAction.SEARCH


@pytest.mark.unit
def test_semantic_passthrough_allows_zero_overlap_when_enabled() -> None:
    from rag_assistant.domain import ChunkRecord

    chunk = ChunkRecord(
        chunk_id="doc-1:p1:c0",
        document_id="doc-1",
        page_number=1,
        chunk_index=0,
        text="Use BFS or Dijkstra for shortest paths.",
        token_count=8,
    )
    results = [RetrievalResult(chunk=chunk, dense_rank=1, dense_score=0.62)]

    strict_assessor = EvidenceAssessor(min_term_overlap=0.35, allow_semantic_passthrough=False)
    assert strict_assessor.assess("minimum distance routing", results).is_sufficient is False

    semantic_assessor = EvidenceAssessor(min_term_overlap=0.35, allow_semantic_passthrough=True)
    assessed = semantic_assessor.assess("minimum distance routing", results)
    assert assessed.is_sufficient is True
    assert assessed.reason_category == "semantic_passthrough"



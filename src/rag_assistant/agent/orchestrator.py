"""Main conversational RAG orchestrator tying routing, retrieval, recovery, and citations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from rag_assistant.agent.expansion import build_expanded_query, expand_query_with_llm
from rag_assistant.agent.router import DeterministicRouter, is_overview_query
from rag_assistant.domain.errors import ProviderUnavailableError, StructuredOutputError
from rag_assistant.domain.models import (
    AgentResponse,
    AgentResponseStatus,
    ConversationMessage,
    EvidenceAssessment,
    GroundedAnswerDraft,
    RetrievalResult,
    RouteAction,
    RouteDecision,
)
from rag_assistant.domain.protocols import LLMProvider
from rag_assistant.generation.citations import validate_citations
from rag_assistant.generation.parser import parse_answer_with_single_repair
from rag_assistant.generation.prompts import (
    GROUNDED_ANSWER_SYSTEM_PROMPT,
    NATURAL_MARKDOWN_SYSTEM_PROMPT,
    build_context_block,
    build_generation_user_prompt,
    build_natural_user_prompt,
)
from rag_assistant.observability.tracing import TraceCollector
from rag_assistant.retrieval.evidence import EvidenceAssessor
from rag_assistant.retrieval.service import HybridRetriever
from rag_assistant.sessions.manager import SessionManager


class _RouterProtocol(Protocol):
    def route(
        self,
        query: str,
        *,
        history: Sequence[ConversationMessage] = (),
        available_document_count: int = 0,
        document_scope: Sequence[str] | None = None,
    ) -> RouteDecision: ...

_CHAT_HELP_ANSWER = (
    "I am your local-first document research assistant. Upload PDFs, build the index, "
    "and ask factual, analytical, or multi-turn follow-up questions. Answers include "
    "validated page citations and an expandable operational trace."
)

_EMPTY_INDEX_ANSWER = (
    "No documents are indexed yet. Upload and index one or more PDF documents before asking "
    "document-grounded questions."
)

_UPLOADED_NOT_INDEXED_ANSWER = (
    "Documents are uploaded, but the search index is currently empty (0 chunks). "
    "Select an available embedding provider in the sidebar and build the index before asking "
    "document-grounded questions."
)

_ABSTENTION_ANSWER = (
    "I could not find sufficient supporting evidence in the indexed documents to answer "
    "that reliably."
)


class RAGAgent:
    """Explicit pure-Python RAG orchestration service with bounded recovery and tracing."""

    def __init__(
        self,
        *,
        retriever: HybridRetriever,
        evidence_assessor: EvidenceAssessor,
        llm: LLMProvider,
        session_manager: SessionManager,
        router: _RouterProtocol | None = None,
        max_query_retries: int = 1,
        max_context_tokens: int = 3000,
        max_follow_ups: int = 3,
        llm_temperature: float = 0.0,
        llm_max_tokens: int = 1024,
        trace_include_rewritten_query: bool = False,
        log_redact_content: bool = True,
    ) -> None:
        self._retriever = retriever
        self._evidence_assessor = evidence_assessor
        self._llm = llm
        self._sessions = session_manager
        self._router = router or DeterministicRouter()
        self._max_query_retries = max(0, min(2, max_query_retries))
        self._max_context_tokens = max_context_tokens
        self._max_follow_ups = max(0, min(3, max_follow_ups))
        self._llm_temperature = llm_temperature
        self._llm_max_tokens = llm_max_tokens
        self._trace_include_rewritten_query = trace_include_rewritten_query
        self._log_redact_content = log_redact_content

    def answer(
        self,
        query: str,
        *,
        session_id: str,
        document_scope: Sequence[str] | None = None,
        top_k: int | None = None,
        available_document_count: int = 0,
        indexed_chunk_count: int | None = None,
    ) -> AgentResponse:
        trace = TraceCollector(redact_content=self._log_redact_content)
        session = self._sessions.get_session(session_id)
        effective_scope = (
            list(document_scope)
            if document_scope is not None
            else (list(session.document_scope) if session.document_scope is not None else None)
        )
        history = list(session.messages)

        with trace.stage("agent.route") as route_attrs:
            decision = self._router.route(
                query,
                history=history,
                available_document_count=available_document_count,
                document_scope=effective_scope,
            )
            route_attrs["action"] = decision.action.value
            route_attrs["reason_category"] = decision.reason_category

        if decision.action == RouteAction.CHAT:
            self._sessions.append_message(
                session_id, "user", query, document_scope=effective_scope
            )
            self._sessions.append_message(
                session_id, "assistant", _CHAT_HELP_ANSWER, document_scope=effective_scope
            )
            return AgentResponse(
                answer=_CHAT_HELP_ANSWER,
                status=AgentResponseStatus.CHAT,
                operational_trace=trace.events,
                latency_ms=trace.total_latency_ms,
                session_id=session_id,
            )

        if decision.action == RouteAction.CLARIFY:
            clarification = (
                decision.clarification_question
                or "Could you clarify your question or target document?"
            )
            self._sessions.append_message(
                session_id, "user", query, document_scope=effective_scope
            )
            self._sessions.append_message(
                session_id, "assistant", clarification, document_scope=effective_scope
            )
            return AgentResponse(
                answer=clarification,
                clarification_question=clarification,
                status=AgentResponseStatus.CLARIFICATION_REQUIRED,
                operational_trace=trace.events,
                latency_ms=trace.total_latency_ms,
                session_id=session_id,
            )

        search_query = decision.rewritten_query or query.strip()
        if decision.reason_category == "followup_rewritten":
            if self._trace_include_rewritten_query:
                trace.record(
                    "agent.query_rewrite",
                    rewritten=True,
                    query_preview=search_query[:200],
                )
            else:
                trace.record("agent.query_rewrite", rewritten=True)

        # Overview/topic-listing meta queries sample evenly across all scoped documents
        # instead of failing lexical-overlap checks on terms like "topics" or "files".
        overview_mode = decision.is_overview or is_overview_query(search_query)
        if overview_mode:
            best_results = self._retriever.sample_corpus_overview(
                document_scope=effective_scope,
                max_chunks=max(top_k or 0, 8),
                trace=trace,
            )
            best_assessment = EvidenceAssessment(
                is_sufficient=bool(best_results),
                should_retry=False,
                reason_category="corpus_overview_sampled" if best_results else "no_candidates",
                quality_score=1.0 if best_results else 0.0,
                threshold_calibrated=False,
                term_overlap=0.0,
                candidate_count=len(best_results),
            )
        else:
            # Initial retrieval + evidence assessment.
            best_results, best_assessment = self._retrieve_with_bounded_recovery(
                search_query=search_query,
                document_scope=effective_scope,
                top_k=top_k,
                trace=trace,
            )

        if not best_results:
            if indexed_chunk_count == 0 and available_document_count > 0:
                answer_text = _UPLOADED_NOT_INDEXED_ANSWER
            elif available_document_count == 0 or indexed_chunk_count == 0:
                answer_text = _EMPTY_INDEX_ANSWER
            else:
                answer_text = _ABSTENTION_ANSWER
            self._sessions.append_message(
                session_id, "user", query, document_scope=effective_scope
            )
            self._sessions.append_message(
                session_id, "assistant", answer_text, document_scope=effective_scope
            )
            return AgentResponse(
                answer=answer_text,
                status=AgentResponseStatus.ABSTAINED,
                operational_trace=trace.events,
                latency_ms=trace.total_latency_ms,
                session_id=session_id,
            )

        if not best_assessment.is_sufficient:
            trace.record(
                "agent.abstain",
                reason_category=best_assessment.reason_category,
                term_overlap=best_assessment.term_overlap,
                threshold_calibrated=best_assessment.threshold_calibrated,
            )
            self._sessions.append_message(
                session_id, "user", query, document_scope=effective_scope
            )
            self._sessions.append_message(
                session_id, "assistant", _ABSTENTION_ANSWER, document_scope=effective_scope
            )
            return AgentResponse(
                answer=_ABSTENTION_ANSWER,
                status=AgentResponseStatus.ABSTAINED,
                operational_trace=trace.events,
                latency_ms=trace.total_latency_ms,
                session_id=session_id,
            )

        # Grounded generation with untrusted-context boundary and strict citation validation.
        context_block, source_map = build_context_block(
            best_results, max_context_tokens=self._max_context_tokens
        )
        conversation_summary = "\n".join(
            f"{m.role}: {m.content[:240]}" for m in history[-4:]
        )
        use_natural_markdown = self._llm.provider_name != "mock"
        if use_natural_markdown:
            sys_prompt = NATURAL_MARKDOWN_SYSTEM_PROMPT
            user_prompt = build_natural_user_prompt(
                question=search_query,
                context_block=context_block,
                conversation_summary=conversation_summary,
                overview_mode=overview_mode,
            )
        else:
            sys_prompt = GROUNDED_ANSWER_SYSTEM_PROMPT
            user_prompt = build_generation_user_prompt(
                question=search_query,
                context_block=context_block,
                conversation_summary=conversation_summary,
                overview_mode=overview_mode,
            )

        try:
            with trace.stage("generation.llm", model=self._llm.model_name) as gen_attrs:
                raw_output = self._llm.generate(
                    system_prompt=sys_prompt,
                    user_prompt=user_prompt,
                    json_mode=not use_natural_markdown,
                    temperature=self._llm_temperature,
                    max_tokens=self._llm_max_tokens,
                )
                gen_attrs["provider"] = self._llm.provider_name
                gen_attrs["mode"] = "markdown" if use_natural_markdown else "json"
        except ProviderUnavailableError as exc:
            trace.record("generation.error", error_code=exc.error_code)
            return AgentResponse(
                answer=exc.safe_message,
                status=AgentResponseStatus.ERROR,
                error_code=exc.error_code,
                operational_trace=trace.events,
                latency_ms=trace.total_latency_ms,
                session_id=session_id,
            )

        if use_natural_markdown:
            cleaned_raw = raw_output.strip()
            is_abstain = (
                not cleaned_raw
                or cleaned_raw.upper() == "NO_EVIDENCE"
                or cleaned_raw.upper().startswith("NO_EVIDENCE")
            )
            draft = GroundedAnswerDraft(
                answer=cleaned_raw[:8000] if not is_abstain else _ABSTENTION_ANSWER,
                source_ids=[],
                follow_ups=[],
                abstained=is_abstain,
            )
            trace.record("generation.parse", mode="markdown", abstained=is_abstain)
        else:
            try:
                draft, repair_used = parse_answer_with_single_repair(
                    raw_output, llm=self._llm, max_repair_attempts=1
                )
                trace.record("generation.parse", repair_used=repair_used)
            except (StructuredOutputError, ProviderUnavailableError) as exc:
                trace.record("generation.parse_failed", error_code=exc.error_code)
                return AgentResponse(
                    answer=exc.safe_message,
                    status=AgentResponseStatus.ERROR,
                    error_code=exc.error_code,
                    operational_trace=trace.events,
                    latency_ms=trace.total_latency_ms,
                    session_id=session_id,
                )

        allowed_docs = set(effective_scope) if effective_scope is not None else None
        validated = validate_citations(
            draft,
            source_map=source_map,
            allowed_document_ids=allowed_docs,
            max_follow_ups=self._max_follow_ups,
        )
        trace.record(
            "citations.validated",
            valid_count=len(validated.citations),
            dropped_count=len(validated.dropped_source_ids),
            source_ids=[c.source_id for c in validated.citations],
        )

        # If the LLM explicitly abstained or produced zero valid citations for a factual answer.
        if draft.abstained:
            status = AgentResponseStatus.ABSTAINED
            final_answer = validated.answer or _ABSTENTION_ANSWER
        elif not validated.citations:
            status = AgentResponseStatus.ABSTAINED
            final_answer = _ABSTENTION_ANSWER
            warnings = [*validated.warnings, "No verifiable citations matched the answer."]
            validated = validated.__class__(
                answer=final_answer,
                citations=[],
                follow_ups=[],
                dropped_source_ids=validated.dropped_source_ids,
                warnings=warnings,
            )
        else:
            status = AgentResponseStatus.ANSWERED
            final_answer = validated.answer

        self._sessions.append_message(session_id, "user", query, document_scope=effective_scope)
        self._sessions.append_message(
            session_id, "assistant", final_answer, document_scope=effective_scope
        )
        return AgentResponse(
            answer=final_answer,
            citations=validated.citations,
            follow_ups=validated.follow_ups,
            status=status,
            operational_trace=trace.events,
            latency_ms=trace.total_latency_ms,
            session_id=session_id,
            warnings=validated.warnings,
        )

    def _retrieve_with_bounded_recovery(
        self,
        *,
        search_query: str,
        document_scope: Sequence[str] | None,
        top_k: int | None,
        trace: TraceCollector,
    ) -> tuple[list[RetrievalResult], EvidenceAssessment]:
        best_results = self._retriever.retrieve(
            search_query,
            document_scope=document_scope,
            top_k=top_k,
            mode="hybrid_rerank",
            trace=trace,
        )
        best_assessment = self._evidence_assessor.assess(
            search_query,
            best_results,
            can_retry=self._max_query_retries > 0,
        )
        trace.record(
            "evidence.assessed",
            attempt=0,
            is_sufficient=best_assessment.is_sufficient,
            reason_category=best_assessment.reason_category,
            term_overlap=best_assessment.term_overlap,
            candidate_count=best_assessment.candidate_count,
            threshold_calibrated=best_assessment.threshold_calibrated,
        )

        if best_assessment.is_sufficient or self._max_query_retries == 0:
            return best_results, best_assessment

        for attempt in range(self._max_query_retries):
            expanded = (
                expand_query_with_llm(search_query, llm=self._llm, attempt_index=attempt)
                if self._llm.provider_name != "mock"
                else build_expanded_query(search_query, attempt_index=attempt)
            )
            if not expanded:
                trace.record("retrieval.retry_skipped", attempt=attempt + 1, reason="no_expansion")
                break
            trace.record(
                "retrieval.retry_triggered",
                attempt=attempt + 1,
                reason_category=best_assessment.reason_category,
            )
            retry_results = self._retriever.retrieve(
                expanded,
                document_scope=document_scope,
                top_k=top_k,
                mode="hybrid_rerank",
                trace=trace,
            )
            retry_assessment = self._evidence_assessor.assess(
                search_query,
                retry_results,
                can_retry=(attempt + 1) < self._max_query_retries,
            )
            improved = self._evidence_assessor.is_better(retry_assessment, best_assessment)
            trace.record(
                "evidence.assessed",
                attempt=attempt + 1,
                is_sufficient=retry_assessment.is_sufficient,
                improved=improved,
                term_overlap=retry_assessment.term_overlap,
                candidate_count=retry_assessment.candidate_count,
            )
            if improved:
                best_results = retry_results
                best_assessment = retry_assessment
                if best_assessment.is_sufficient:
                    break
            else:
                # Stop early when retry does not improve over baseline.
                break

        return best_results, best_assessment

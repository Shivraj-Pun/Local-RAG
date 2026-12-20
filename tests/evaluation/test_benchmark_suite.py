"""Evaluation harness tests against the 36-question synthetic benchmark corpus."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_assistant.api import RAGApplicationService
from rag_assistant.config import AppSettings
from rag_assistant.evaluation import (
    compute_calibration_curve,
    evaluate_retrieval_modes,
    load_benchmark_questions,
    materialize_benchmark_corpus,
    summarize_agent_behavior,
)
from rag_assistant.generation import MockLLMProvider
from rag_assistant.indexing import DeterministicHashEmbedder
from rag_assistant.retrieval import HybridRetriever, MockLexicalReranker

QUESTIONS_PATH = Path(__file__).parent / "benchmark_questions.json"


@pytest.mark.evaluation
def test_benchmark_suite_runs_and_enforces_quality_gates(tmp_path: Path) -> None:
    questions = load_benchmark_questions(QUESTIONS_PATH)
    assert len(questions) >= 30

    corpus_paths = materialize_benchmark_corpus(tmp_path / "corpus")
    settings = AppSettings(
        _env_file=None,
        data_dir=tmp_path / "data",
        uploads_dir=tmp_path / "data" / "uploads",
        indexes_dir=tmp_path / "data" / "indexes",
        sessions_dir=tmp_path / "data" / "sessions",
        embedding_provider="mock",
        reranker_provider="mock",
        llm_provider="mock",
        chunk_size_tokens=256,
        chunk_overlap_tokens=32,
        min_evidence_term_overlap=0.25,
    )
    embedder = DeterministicHashEmbedder(dimension=256)
    reranker = MockLexicalReranker()
    service = RAGApplicationService(
        settings,
        embedder=embedder,
        reranker=reranker,
        llm=MockLLMProvider(),
    )

    id_to_doc_key: dict[str, str] = {}
    for doc_key, pdf_path in corpus_paths.items():
        outcome = service.ingest_pdf_path(pdf_path)
        id_to_doc_key[outcome.record.document_id] = doc_key
    service.build_or_update_index()

    retriever = HybridRetriever(
        index_store=service.index_store,
        embedder=embedder,
        reranker=reranker,
        final_top_k=5,
    )
    mode_results = evaluate_retrieval_modes(
        retriever=retriever,
        questions=questions,
        id_to_doc_key=id_to_doc_key,
        modes=("dense", "sparse", "hybrid", "hybrid_rerank"),
        k=5,
    )
    by_mode = {m.mode: m for m in mode_results}
    assert by_mode["hybrid_rerank"].recall_at_k >= 0.80
    assert by_mode["hybrid_rerank"].mrr_at_k >= 0.65

    # Run agent behavior checks across all 36 benchmark items.
    records = []
    for item in questions:
        sid = f"eval-{item.id}"
        for prior_q in item.history:
            service.ask(prior_q, session_id=sid)
        resp = service.ask(item.question, session_id=sid)
        # Verify citation validity invariant: every citation references a real doc and page.
        for cit in resp.citations:
            assert cit.document_id in id_to_doc_key
            assert cit.page_number is not None and cit.page_number >= 1
        records.append((item, resp.status, len(resp.citations)))

    behavior = summarize_agent_behavior(records)
    # Note: with offline MockLLMProvider + uncalibrated lexical evidence checks,
    # entity-overlapping unanswerable questions (e.g. q33 mentioning "Project Helios")
    # pass lexical overlap and rely on a grounded LLM to abstain. Report honestly.
    assert behavior["abstention_rate"] >= 0.75
    assert behavior["clarification_rate"] == 1.0
    assert behavior["answerable_citation_rate"] == 1.0


@pytest.mark.evaluation
def test_calibration_curve_computation() -> None:
    samples = [
        (0.9, True),
        (0.7, True),
        (0.55, True),
        (0.45, False),
        (0.2, False),
        (0.1, False),
    ]
    curve = compute_calibration_curve(samples)
    assert curve.best_f1 == 1.0
    assert curve.best_threshold == 0.55
    assert curve.relevant_count == 3
    assert curve.irrelevant_count == 3

"""CLI script to run the version-controlled 36-question RAG benchmark and save a JSON report.

Usage:
    python scripts/run_evaluation.py --embedder mock --reranker mock
    python scripts/run_evaluation.py --embedder sentence_transformers \\
        --reranker cross_encoder --device cuda
"""

from __future__ import annotations

import argparse
import json
import platform
import tempfile
import time
from pathlib import Path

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
from rag_assistant.indexing import DeterministicHashEmbedder, SentenceTransformerEmbedder
from rag_assistant.retrieval import CrossEncoderReranker, HybridRetriever, MockLexicalReranker

DEFAULT_QUESTIONS = (
    Path(__file__).resolve().parents[1] / "tests" / "evaluation" / "benchmark_questions.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Local-RAG evaluation benchmark.")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--embedder", choices=("mock", "sentence_transformers"), default="mock")
    parser.add_argument(
        "--embedding-model",
        default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    )
    parser.add_argument("--reranker", choices=("mock", "cross_encoder", "none"), default="mock")
    parser.add_argument("--reranker-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps", "auto"), default="cpu")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("data/reports/evaluation_report.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    questions = load_benchmark_questions(args.questions)

    with tempfile.TemporaryDirectory(prefix="rag_eval_") as tmp:
        tmp_path = Path(tmp)
        corpus_paths = materialize_benchmark_corpus(tmp_path / "corpus")

        embedder = (
            DeterministicHashEmbedder(dimension=256)
            if args.embedder == "mock"
            else SentenceTransformerEmbedder(
                model_name=args.embedding_model,
                device=args.device,
                batch_size=16,
            )
        )
        if args.reranker == "mock":
            reranker = MockLexicalReranker()
        elif args.reranker == "cross_encoder":
            reranker = CrossEncoderReranker(
                model_name=args.reranker_model,
                device=args.device,
                batch_size=16,
            )
        else:
            reranker = None

        settings = AppSettings(
            _env_file=None,
            data_dir=tmp_path / "data",
            uploads_dir=tmp_path / "data" / "uploads",
            indexes_dir=tmp_path / "data" / "indexes",
            sessions_dir=tmp_path / "data" / "sessions",
            compute_device=args.device,
            embedding_provider=args.embedder,
            embedding_model=embedder.model_name,
            reranker_enabled=reranker is not None,
            reranker_provider=args.reranker,
            reranker_model=reranker.model_name if reranker else "none",
            llm_provider="mock",
            chunk_size_tokens=256,
            chunk_overlap_tokens=32,
            final_top_k=args.top_k,
            min_evidence_term_overlap=0.25,
        )

        service = RAGApplicationService(
            settings,
            embedder=embedder,
            reranker=reranker,
            llm=MockLLMProvider(),
        )

        t_ingest = time.perf_counter()
        id_to_doc_key: dict[str, str] = {}
        for doc_key, pdf_path in corpus_paths.items():
            outcome = service.ingest_pdf_path(pdf_path)
            id_to_doc_key[outcome.record.document_id] = doc_key
        ingest_ms = (time.perf_counter() - t_ingest) * 1000.0

        t_index = time.perf_counter()
        summary = service.build_or_update_index()
        index_ms = (time.perf_counter() - t_index) * 1000.0

        retriever = HybridRetriever(
            index_store=service.index_store,
            embedder=embedder,
            reranker=reranker,
            final_top_k=args.top_k,
        )
        modes = (
            ("dense", "sparse", "hybrid", "hybrid_rerank")
            if reranker
            else ("dense", "sparse", "hybrid")
        )
        retrieval_metrics = evaluate_retrieval_modes(
            retriever=retriever,
            questions=questions,
            id_to_doc_key=id_to_doc_key,
            modes=modes,
            k=args.top_k,
        )

        # Collect reranker score distribution for honest calibration inspection.
        cal_pairs: list[tuple[float, bool]] = []
        if reranker is not None:
            for q in questions:
                if q.answerability != "answerable" or not q.expected_evidence or q.history:
                    continue
                gold = {f"{ev.doc_key}:p{ev.page}" for ev in q.expected_evidence}
                hits = retriever.retrieve(q.question, top_k=10, mode="hybrid_rerank")
                for hit in hits:
                    if hit.reranker_score is None:
                        continue
                    doc_key = id_to_doc_key.get(hit.chunk.document_id, hit.chunk.document_id)
                    key = f"{doc_key}:p{hit.chunk.page_number or 0}"
                    cal_pairs.append((hit.reranker_score, key in gold))

        calibration = compute_calibration_curve(cal_pairs) if cal_pairs else None

        agent_records = []
        for item in questions:
            sid = f"eval-{item.id}"
            for prior_q in item.history:
                service.ask(prior_q, session_id=sid)
            resp = service.ask(item.question, session_id=sid)
            agent_records.append((item, resp.status, len(resp.citations)))

        behavior = summarize_agent_behavior(agent_records)

        report = {
            "environment": {
                "os": platform.platform(),
                "python": platform.python_version(),
                "device": args.device,
                "embedder": embedder.model_name,
                "embedder_provider": embedder.provider_name,
                "reranker": reranker.model_name if reranker else None,
                "reranker_provider": reranker.provider_name if reranker else None,
                "llm_provider": "mock",
            },
            "corpus": {
                "document_count": len(corpus_paths),
                "chunk_count": summary.chunk_count,
                "question_count": len(questions),
                "ingest_ms": round(ingest_ms, 2),
                "index_build_ms": round(index_ms, 2),
            },
            "retrieval_metrics": [m.model_dump() for m in retrieval_metrics],
            "calibration_analysis": calibration.model_dump() if calibration else None,
            "agent_behavior": behavior,
            "limitations": [
                (
                    "Synthetic 3-document benchmark (8 pages, 36 labelled questions); "
                    "does not represent large noisy real-world corpora."
                ),
                (
                    "Answer generation uses MockLLMProvider unless evaluated separately "
                    "with a live local Ollama LLM."
                ),
                (
                    "Entity-overlapping unanswerable questions (e.g. q33 mentioning "
                    "Project Helios) rely on LLM-level grounding to abstain; lexical "
                    "overlap alone cannot reject them."
                ),
                "Do not copy calibration thresholds across different reranker models or corpora.",
            ],
        }

        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

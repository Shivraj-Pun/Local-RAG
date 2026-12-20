"""Application service facade separating UI/CLI from core RAG business logic."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from rag_assistant.agent.orchestrator import RAGAgent
from rag_assistant.agent.router import DeterministicRouter, LLMRouter
from rag_assistant.config.settings import AppSettings
from rag_assistant.domain.errors import IndexCorruptError, IndexIncompatibleError
from rag_assistant.domain.models import AgentResponse, DocumentRecord, IngestionStatus
from rag_assistant.domain.protocols import EmbeddingProvider, LLMProvider, RerankerProvider
from rag_assistant.generation.llm import MockLLMProvider, OllamaLLMProvider
from rag_assistant.indexing.chunking import Chunker
from rag_assistant.indexing.embeddings import DeterministicHashEmbedder, SentenceTransformerEmbedder
from rag_assistant.indexing.store import IndexBuildSummary, IndexStore
from rag_assistant.ingestion.extractor import PyMuPDFExtractor
from rag_assistant.ingestion.ocr import TesseractOCRProvider
from rag_assistant.ingestion.service import IngestionOutcome, IngestionService
from rag_assistant.observability.logging import configure_logging
from rag_assistant.retrieval.evidence import EvidenceAssessor, load_calibration_metadata
from rag_assistant.retrieval.reranker import CrossEncoderReranker, MockLexicalReranker
from rag_assistant.retrieval.service import HybridRetriever
from rag_assistant.sessions.manager import SessionManager


@dataclass(frozen=True)
class SystemStatus:
    """Safe operational status snapshot for UI/CLI display."""

    document_count: int
    indexed_chunk_count: int
    embedding_model: str
    reranker_model: str | None
    llm_model: str
    llm_provider: str
    llm_available: bool
    index_warning: str | None = None
    calibrated_threshold_active: bool = False
    ocr_available: bool = False
    ocr_enabled: bool = False


class RAGApplicationService:
    """High-level facade called by Streamlit UI, CLI scripts, and integration tests."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        embedder: EmbeddingProvider | None = None,
        reranker: RerankerProvider | None = None,
        llm: LLMProvider | None = None,
    ) -> None:
        self._settings = settings
        self._settings.ensure_directories()
        configure_logging(level=settings.log_level, redact_content=settings.log_redact_content)

        self._embedder = embedder or self._build_embedder(settings)
        self._reranker = reranker if reranker is not None else self._build_reranker(settings)
        self._llm = llm or self._build_llm(settings)

        self._ocr_provider: TesseractOCRProvider | None = None
        if settings.enable_ocr:
            candidate_ocr = TesseractOCRProvider()
            if candidate_ocr.is_available():
                self._ocr_provider = candidate_ocr

        self._extractor = PyMuPDFExtractor(
            max_pages=settings.max_pdf_pages,
            max_extraction_seconds=settings.max_extraction_seconds,
            min_text_chars_per_page=settings.min_text_chars_per_page,
            ocr_provider=self._ocr_provider,
        )
        self._ingestion = IngestionService(
            uploads_dir=settings.uploads_dir,
            extractor=self._extractor,
            max_upload_bytes=settings.max_upload_bytes,
        )
        self._chunker = Chunker(
            chunk_size_tokens=settings.chunk_size_tokens,
            chunk_overlap_tokens=settings.chunk_overlap_tokens,
            approx_chars_per_token=settings.approx_chars_per_token,
        )
        self._index_store = IndexStore(
            indexes_dir=settings.indexes_dir,
            embedder=self._embedder,
            chunk_size_tokens=settings.chunk_size_tokens,
            chunk_overlap_tokens=settings.chunk_overlap_tokens,
            tokenizer_version=settings.tokenizer_version,
            config_fingerprint=settings.index_config_fingerprint(),
            embedding_normalized=settings.embedding_normalize,
        )

        self._index_warning: str | None = None
        try:
            self._index_store.load(require_compatible=True)
        except (IndexCorruptError, IndexIncompatibleError) as exc:
            self._index_warning = exc.safe_message

        calibration = None
        if settings.calibration_metadata_path is not None and self._reranker is not None:
            calibration = load_calibration_metadata(
                settings.calibration_metadata_path,
                expected_model=self._reranker.model_name,
            )

        self._retriever = HybridRetriever(
            index_store=self._index_store,
            embedder=self._embedder,
            reranker=self._reranker,
            dense_top_k=settings.dense_top_k,
            sparse_top_k=settings.sparse_top_k,
            rrf_k=settings.rrf_k,
            rerank_top_k=settings.rerank_top_k,
            final_top_k=settings.final_top_k,
        )
        allow_semantic = (
            self._embedder.provider_name != "mock" and self._llm.provider_name != "mock"
        )
        self._assessor = EvidenceAssessor(
            min_term_overlap=settings.min_evidence_term_overlap,
            calibration=calibration,
            allow_semantic_passthrough=allow_semantic,
        )
        self._sessions = SessionManager(
            sessions_dir=settings.sessions_dir,
            max_turns=settings.session_max_turns,
            max_history_tokens=settings.session_max_history_tokens,
            persist=settings.persist_sessions,
        )
        router = (
            LLMRouter(llm=self._llm)
            if self._llm.provider_name != "mock"
            else DeterministicRouter()
        )
        self._agent = RAGAgent(
            retriever=self._retriever,
            evidence_assessor=self._assessor,
            llm=self._llm,
            session_manager=self._sessions,
            router=router,
            max_query_retries=settings.max_query_retries,
            max_context_tokens=settings.max_context_tokens,
            max_follow_ups=settings.max_follow_ups,
            llm_temperature=settings.llm_temperature,
            llm_max_tokens=settings.llm_max_tokens,
            trace_include_rewritten_query=settings.trace_include_rewritten_query,
            log_redact_content=settings.log_redact_content,
        )

    @staticmethod
    def _build_embedder(settings: AppSettings) -> EmbeddingProvider:
        if settings.embedding_provider == "mock":
            return DeterministicHashEmbedder(normalize=settings.embedding_normalize)
        return SentenceTransformerEmbedder(
            model_name=settings.embedding_model,
            device=settings.compute_device,
            batch_size=settings.embedding_batch_size,
            normalize=settings.embedding_normalize,
        )

    @staticmethod
    def _build_reranker(settings: AppSettings) -> RerankerProvider | None:
        if not settings.reranker_enabled or settings.reranker_provider == "none":
            return None
        if settings.reranker_provider == "mock":
            return MockLexicalReranker()
        return CrossEncoderReranker(
            model_name=settings.reranker_model,
            device=settings.compute_device,
            batch_size=settings.reranker_batch_size,
        )

    @staticmethod
    def _build_llm(settings: AppSettings) -> LLMProvider:
        if settings.llm_provider == "mock":
            return MockLLMProvider()
        return OllamaLLMProvider(
            base_url=settings.ollama_base_url,
            model_name=settings.ollama_model,
            timeout_seconds=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )

    @property
    def settings(self) -> AppSettings:
        return self._settings

    @property
    def index_store(self) -> IndexStore:
        return self._index_store

    def get_status(self) -> SystemStatus:
        return SystemStatus(
            document_count=len(self._ingestion.list_documents()),
            indexed_chunk_count=self._index_store.chunk_count,
            embedding_model=self._embedder.model_name,
            reranker_model=self._reranker.model_name if self._reranker else None,
            llm_model=self._llm.model_name,
            llm_provider=self._llm.provider_name,
            llm_available=self._llm.is_available(),
            index_warning=self._index_warning,
            calibrated_threshold_active=self._assessor.is_calibrated,
            ocr_available=TesseractOCRProvider().is_available(),
            ocr_enabled=self._ocr_provider is not None,
        )

    def list_documents(self) -> list[DocumentRecord]:
        return self._ingestion.list_documents()

    def get_document_path(self, document_id: str) -> Path | None:
        return self._ingestion.get_document_path(document_id)

    def ingest_pdf_bytes(
        self,
        data: bytes,
        filename: str,
        *,
        declared_mime: str | None = None,
    ) -> IngestionOutcome:
        return self._ingestion.ingest_bytes(data, filename, declared_mime=declared_mime)

    def ingest_pdf_path(self, path: Path) -> IngestionOutcome:
        return self._ingestion.ingest_path(path)

    def build_or_update_index(self, *, force_rebuild: bool = False) -> IndexBuildSummary:
        """Index new/updated documents while reusing embeddings for unchanged ones."""
        docs = self._ingestion.list_documents()
        doc_chunks = {}
        doc_hashes = {}
        doc_diagnostics: dict[str, tuple[list[int], list[int], list[str]]] = {}
        for doc in docs:
            if doc.ingestion_status == IngestionStatus.FAILED:
                continue
            if (
                not force_rebuild
                and self._index_warning is None
                and self._index_store.has_document_with_hash(doc.document_id, doc.content_hash)
            ):
                continue
            file_path = self._ingestion.get_document_path(doc.document_id)
            if file_path is None:
                continue
            pages = self._extractor.extract(file_path)
            scanned = [
                p.page_number
                for p in pages
                if p.diagnostics.is_scanned_candidate and not p.diagnostics.ocr_applied
            ]
            blank = [p.page_number for p in pages if p.diagnostics.is_blank]
            warnings: list[str] = []
            if scanned:
                warnings.append(f"OCR required for pages: {scanned}")
            if blank:
                warnings.append(f"Blank pages detected: {blank}")
            doc_diagnostics[doc.document_id] = (scanned, blank, warnings)
            doc_chunks[doc.document_id] = self._chunker.chunk_document(doc, pages)
            doc_hashes[doc.document_id] = doc.content_hash

        summary = self._index_store.upsert_documents(
            document_chunks=doc_chunks,
            document_hashes=doc_hashes,
            force_rebuild=force_rebuild or self._index_warning is not None,
        )
        for doc_id in doc_chunks:
            scanned, blank, warnings = doc_diagnostics[doc_id]
            self._ingestion.update_status(
                doc_id,
                IngestionStatus.INDEXED,
                scanned_pages=scanned,
                blank_pages=blank,
                warnings=warnings,
            )
        self._index_warning = None
        return summary

    def delete_document(self, document_id: str) -> bool:
        deleted = self._ingestion.delete_document(document_id)
        if deleted:
            self._index_store.delete_documents([document_id])
        return deleted

    @staticmethod
    def _infer_document_scope(
        query: str, documents: Sequence[DocumentRecord]
    ) -> list[str] | None:
        """Infer document scope when a query explicitly names document(s) like 'part 2'."""
        lower_q = query.lower()
        import re

        matched: list[str] = []
        for doc in documents:
            stem = Path(doc.display_name).stem.lower()
            if stem and stem in lower_q:
                matched.append(doc.document_id)
                continue
            part_match = re.search(r"\bpart\s*\d+\b", stem)
            if part_match:
                token = part_match.group(0)
                pattern = r"\b" + re.escape(token).replace(r"\ ", r"\s*") + r"\b"
                if re.search(pattern, lower_q):
                    matched.append(doc.document_id)
        return matched or None

    def ask(
        self,
        query: str,
        *,
        session_id: str,
        document_scope: Sequence[str] | None = None,
        top_k: int | None = None,
    ) -> AgentResponse:
        docs = self._ingestion.list_documents()
        effective_scope = (
            list(document_scope)
            if document_scope is not None
            else self._infer_document_scope(query, docs)
        )
        return self._agent.answer(
            query,
            session_id=session_id,
            document_scope=effective_scope,
            top_k=top_k,
            available_document_count=len(docs),
            indexed_chunk_count=self._index_store.chunk_count,
        )

    def reset_session(self, session_id: str) -> None:
        self._sessions.reset_session(session_id)

    def delete_session(self, session_id: str) -> bool:
        return self._sessions.delete_session(session_id)

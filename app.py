"""Thin Streamlit UI calling RAGApplicationService only (no business logic in callbacks)."""

from __future__ import annotations

import re
import uuid
from pathlib import Path

import streamlit as st

from rag_assistant.api import RAGApplicationService
from rag_assistant.config import load_settings
from rag_assistant.domain import AgentResponse, IngestionStatus, RAGError
from rag_assistant.ingestion import TesseractOCRProvider

_DISPLAY_CITATION_RE = re.compile(r"\s*\[S\d+(?:\s*,\s*S\d+)*\]\s*")


def _format_clean_answer(text: str) -> str:
    """Remove inline [S#] citation tags from user-visible answer text."""
    lines: list[str] = []
    for line in text.splitlines():
        cleaned = _DISPLAY_CITATION_RE.sub(" ", line)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
        # Preserve leading indentation for Markdown nested bullets cleanly.
        indent_len = len(line) - len(line.lstrip(" "))
        if cleaned.strip():
            lines.append((" " * indent_len) + cleaned.strip())
        else:
            lines.append("")
    return "\n".join(lines).strip()

st.set_page_config(
    page_title="Local-RAG Assistant",
    page_icon="📄",
    layout="wide",
)


def _get_service(
    *,
    llm_provider: str,
    ollama_model: str,
    embedding_provider: str,
    reranker_provider: str,
    final_top_k: int,
    enable_ocr: bool,
    persist_sessions: bool,
    log_redact_content: bool,
    trace_include_rewritten_query: bool,
) -> RAGApplicationService:
    cache_key = (
        llm_provider,
        ollama_model,
        embedding_provider,
        reranker_provider,
        final_top_k,
        enable_ocr,
        persist_sessions,
        log_redact_content,
        trace_include_rewritten_query,
    )
    if st.session_state.get("service_key") != cache_key:
        settings = load_settings(
            llm_provider=llm_provider,
            ollama_model=ollama_model,
            embedding_provider=embedding_provider,
            reranker_provider=reranker_provider,
            final_top_k=final_top_k,
            rerank_top_k=max(20, final_top_k),
            enable_ocr=enable_ocr,
            persist_sessions=persist_sessions,
            log_redact_content=log_redact_content,
            trace_include_rewritten_query=trace_include_rewritten_query,
        )
        st.session_state["service"] = RAGApplicationService(settings)
        st.session_state["service_key"] = cache_key
    return st.session_state["service"]  # type: ignore[no-any-return]


def _render_response(
    resp: AgentResponse,
    *,
    msg_index: int,
    show_sources: bool = False,
    show_trace: bool = False,
) -> str | None:
    """Render clean answer text, optional source cards, follow-ups, and optional trace."""
    clicked_followup: str | None = None
    st.markdown(_format_clean_answer(resp.answer))

    if resp.warnings:
        for warn in resp.warnings:
            st.warning(warn)

    if show_sources and resp.citations:
        with st.expander(f"Sources ({len(resp.citations)})", expanded=False):
            for cit in resp.citations:
                page_txt = f"Page {cit.page_number}" if cit.page_number else "Page unknown"
                st.markdown(
                    f"**[{cit.source_id}] {cit.display_name}** — {page_txt}  \n"
                    f"`{cit.chunk_id}`"
                )
                if cit.quoted_support:
                    st.caption(f"> {cit.quoted_support}")

    if resp.follow_ups:
        cols = st.columns(len(resp.follow_ups))
        for col_idx, suggestion in enumerate(resp.follow_ups):
            if cols[col_idx].button(suggestion, key=f"fu_{msg_index}_{col_idx}"):
                clicked_followup = suggestion

    if show_trace:
        with st.expander(f"Execution Trace ({resp.latency_ms:.1f} ms)"):
            st.caption(
                "Operational events only (routing, retrieval counts, timings, retries, and "
                "citation checks). Hidden model reasoning is never exposed."
            )
            for event in resp.operational_trace:
                attrs = ", ".join(f"{k}={v}" for k, v in event.safe_attributes.items())
                st.text(f"{event.event_name} [{event.duration_ms:.1f} ms] {attrs}")

    return clicked_followup


def main() -> None:
    st.title("Intelligent Knowledge Retrieval & RAG Assistant")
    st.caption("Local-first PDF research with hybrid retrieval, validated citations, and traces.")

    if "session_id" not in st.session_state:
        st.session_state["session_id"] = f"sess-{uuid.uuid4().hex[:10]}"
    if "chat_log" not in st.session_state:
        st.session_state["chat_log"] = []
    if "queued_prompt" not in st.session_state:
        st.session_state["queued_prompt"] = None
    if "flash_messages" not in st.session_state:
        st.session_state["flash_messages"] = []

    with st.sidebar:
        st.header("Settings")
        # Default to fast offline check if user has not started Ollama yet;
        # users can switch providers cleanly in the sidebar.
        llm_provider = st.selectbox("LLM Provider", ["ollama", "mock"], index=0)
        ollama_model = st.text_input("Ollama Model", value="qwen2.5:3b")
        embedding_provider = st.selectbox(
            "Embedding Provider", ["sentence_transformers", "mock"], index=0
        )
        reranker_provider = st.selectbox(
            "Reranker Provider", ["cross_encoder", "mock", "none"], index=0
        )
        final_top_k = st.slider("Final top-k sources", min_value=1, max_value=15, value=5)
        ocr_detected = TesseractOCRProvider().is_available()
        enable_ocr = st.checkbox(
            "Enable OCR for scanned PDFs",
            value=ocr_detected,
            disabled=not ocr_detected,
            help=(
                "Uses local Tesseract OCR on image-only PDF pages."
                if ocr_detected
                else "Install Tesseract OCR and pytesseract to enable."
            ),
        )

        st.subheader("Privacy & Display")
        show_sources = st.checkbox("Show sources panel", value=False)
        show_trace = st.checkbox("Show execution trace", value=False)
        log_redact = st.checkbox("Redact content from logs/traces", value=True)
        show_rewrite = st.checkbox("Include rewritten query in trace", value=False)
        persist_sessions = st.checkbox("Persist session history locally", value=False)

        try:
            service = _get_service(
                llm_provider=llm_provider,
                ollama_model=ollama_model,
                embedding_provider=embedding_provider,
                reranker_provider=reranker_provider,
                final_top_k=final_top_k,
                enable_ocr=enable_ocr,
                persist_sessions=persist_sessions,
                log_redact_content=log_redact,
                trace_include_rewritten_query=show_rewrite,
            )
        except RAGError as exc:
            st.error(exc.safe_message)
            st.stop()

        status = service.get_status()
        st.divider()
        st.subheader("System Status")
        st.write(
            f"Documents: **{status.document_count}** | Chunks: **{status.indexed_chunk_count}**"
        )
        st.write(
            f"LLM: `{status.llm_model}` "
            f"({'online' if status.llm_available else 'offline'})"
        )
        cal_label = "yes" if status.calibrated_threshold_active else "no"
        ocr_label = "enabled" if status.ocr_enabled else (
            "available" if status.ocr_available else "unavailable"
        )
        st.write(f"Calibrated threshold: **{cal_label}** | OCR: **{ocr_label}**")
        if status.index_warning:
            st.warning(status.index_warning)
        if not status.llm_available and status.llm_provider == "ollama":
            st.info(
                "Ollama server is unreachable. Start Ollama or switch LLM Provider to `mock` "
                "for offline testing."
            )

        if st.session_state["flash_messages"]:
            for level, text in st.session_state["flash_messages"]:
                if level == "error":
                    st.error(text)
                elif level == "warning":
                    st.warning(text)
                elif level == "info":
                    st.info(text)
                else:
                    st.success(text)
            st.session_state["flash_messages"] = []

        st.divider()
        st.subheader("Document Upload")
        uploaded_files = st.file_uploader(
            "Upload PDF files", type=["pdf"], accept_multiple_files=True
        )
        if uploaded_files and st.button("Ingest & Index Uploads", type="primary"):
            messages: list[tuple[str, str]] = []
            with st.spinner("Ingesting and indexing documents..."):
                for uploaded in uploaded_files:
                    try:
                        outcome = service.ingest_pdf_bytes(
                            uploaded.getvalue(),
                            uploaded.name,
                            declared_mime=uploaded.type or "application/pdf",
                        )
                        if outcome.is_duplicate:
                            messages.append(
                                ("info", f"Duplicate skipped: {outcome.record.display_name}")
                            )
                        elif outcome.record.ingestion_status == IngestionStatus.PARTIAL_OCR_NEEDED:
                            messages.append(
                                (
                                    "warning",
                                    f"{outcome.record.display_name}: OCR needed for pages "
                                    f"{outcome.record.scanned_pages}",
                                )
                            )
                        else:
                            messages.append(
                                ("success", f"Ingested: {outcome.record.display_name}")
                            )
                    except RAGError as exc:
                        messages.append(("error", f"{uploaded.name}: {exc.safe_message}"))
                try:
                    summary = service.build_or_update_index()
                    messages.append(
                        (
                            "success",
                            f"Index ready: {summary.chunk_count} chunks "
                            f"({summary.embedded_chunks} embedded, "
                            f"{summary.reused_chunks} reused).",
                        )
                    )
                except RAGError as exc:
                    messages.append(("error", f"Indexing failed: {exc.safe_message}"))
            st.session_state["flash_messages"] = messages
            st.rerun()

        if st.button("Rebuild Index from Scratch"):
            with st.spinner("Rebuilding index..."):
                try:
                    summary = service.build_or_update_index(force_rebuild=True)
                    st.success(f"Rebuilt {summary.chunk_count} chunks.")
                except RAGError as exc:
                    st.error(exc.safe_message)

        docs = service.list_documents()
        unindexed_count = sum(
            1 for d in docs if d.ingestion_status != IngestionStatus.INDEXED
        )
        st.divider()
        st.subheader("Document Library")
        scope_options: dict[str, str] = {}
        if not docs:
            st.caption("No documents uploaded yet.")
        elif unindexed_count > 0:
            st.warning(
                f"{unindexed_count} document(s) not yet indexed. Check embedding provider "
                "and click **Rebuild Index from Scratch**."
            )
        for doc in docs:
            scope_options[f"{doc.display_name} ({doc.page_count}p)"] = doc.document_id
            col_a, col_b = st.columns([4, 1])
            details = (
                f"**{doc.display_name}**  \n"
                f"{doc.page_count}p · `{doc.ingestion_status.value}`"
            )
            col_a.write(details)
            notes: list[str] = []
            if doc.scanned_pages:
                pages_str = ", ".join(str(p) for p in doc.scanned_pages[:8])
                if len(doc.scanned_pages) > 8:
                    pages_str += ", ..."
                notes.append(f"OCR needed: p{pages_str}")
            if doc.blank_pages:
                blank_str = ", ".join(str(p) for p in doc.blank_pages[:6])
                notes.append(f"Blank: p{blank_str}")
            if notes:
                col_a.caption(" · ".join(notes))
            if col_b.button("Del", key=f"del_{doc.document_id}"):
                service.delete_document(doc.document_id)
                st.rerun()

        selected_labels = st.multiselect(
            "Filter search to documents (optional)",
            options=list(scope_options.keys()),
            default=[],
        )
        doc_scope = [scope_options[label] for label in selected_labels] or None

        st.divider()
        if st.button("Reset Chat Session"):
            service.reset_session(st.session_state["session_id"])
            st.session_state["chat_log"] = []
            st.rerun()

    # Main chat area
    if not st.session_state["chat_log"]:
        if not docs:
            st.info(
                "Upload one or more PDF documents in the sidebar and click "
                "**Ingest & Index Uploads** to begin."
            )
        else:
            st.info("Ask a question about your indexed documents below.")

    for idx, entry in enumerate(st.session_state["chat_log"]):
        with st.chat_message(entry["role"]):
            if entry["role"] == "user":
                st.markdown(entry["content"])
            else:
                clicked = _render_response(
                    entry["response"],
                    msg_index=idx,
                    show_sources=show_sources,
                    show_trace=show_trace,
                )
                if clicked:
                    st.session_state["queued_prompt"] = clicked
                    st.rerun()

    prompt = st.chat_input("Ask a question about your documents...")
    if not prompt and st.session_state.get("queued_prompt"):
        prompt = st.session_state.pop("queued_prompt")

    if prompt:
        st.session_state["chat_log"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"), st.spinner("Searching and verifying evidence..."):
            response = service.ask(
                prompt,
                session_id=st.session_state["session_id"],
                document_scope=doc_scope,
            )
            clicked = _render_response(
                response,
                msg_index=len(st.session_state["chat_log"]),
                show_sources=show_sources,
                show_trace=show_trace,
            )
        st.session_state["chat_log"].append({"role": "assistant", "response": response})
        if clicked:
            st.session_state["queued_prompt"] = clicked
            st.rerun()

    # Helper sanity check to avoid unused Path import warnings when extended with PDF preview.
    _ = Path


if __name__ == "__main__":
    main()

# Product and Technical Specification

## 1. Product goal

Create a local-first conversational document research assistant. Users
upload PDFs, index them, ask questions in natural language, ask
follow-ups that depend on earlier turns, compare information across
documents, and receive answers grounded in traceable page-level
evidence.

Working name: **Intelligent Knowledge Retrieval & RAG Assistant**.

## 2. Target users and primary use cases

-   Students/researchers searching lecture notes, papers and reports.
-   Engineers searching technical manuals and project documentation.
-   Analysts asking questions across multiple reports.
-   Users who need evidence-backed answers rather than generic chatbot
    responses.

Core user journeys: 1. Upload one or more PDFs and inspect ingestion
status. 2. Build or reuse an index without re-embedding unchanged files.
3. Ask a factual question and receive an answer with clickable
source/page references. 4. Ask a follow-up using pronouns or implicit
context. 5. Ask an ambiguous question and receive a focused
clarification. 6. Ask something absent from the corpus and receive a
clear abstention. 7. Inspect operational trace, retrieval candidates and
latency without seeing hidden model reasoning.

## 3. Functional requirements

### FR-01 Document ingestion

-   Accept PDF initially. Keep extractor interface extensible for
    DOCX/TXT later.
-   Validate MIME type, extension, file size, page count and readable
    content.
-   Extract page-level text while preserving page numbers.
-   Detect scanned/image-only pages and report that OCR is required or
    invoke an optional OCR adapter.
-   Normalize whitespace without destroying tables, headings, symbols or
    numeric values.
-   Store original file only in configured local storage.
-   Calculate a content hash and avoid duplicate ingestion.
-   Report per-document status and extraction diagnostics.

### FR-02 Chunking and indexing

-   Chunk by token/character budget with configurable overlap.
-   Preserve document ID, display name, page number, chunk index,
    headings and extraction metadata.
-   Avoid splitting table rows or structured blocks where possible.
-   Generate embeddings in batches.
-   Build dense vector index and sparse BM25 index.
-   Persist index, chunk metadata, model identifiers, dimensions,
    chunking settings and schema version.
-   Reuse embeddings only when content hash and embedding configuration
    match.
-   Detect stale/incompatible indexes and rebuild safely.
-   Use atomic writes or temporary index directories followed by
    promotion.

### FR-03 Conversational routing

Supported actions: - `chat`: greetings and application help. -
`clarify`: genuinely ambiguous questions. - `search`: questions
answerable from indexed documents.

Router output must be validated against a strict schema. If router
output is malformed, use a deterministic safe fallback to search with
the original query, except obvious greetings/help. The router must not
decide factual answers.

### FR-04 Contextual query rewriting

-   Use bounded recent history and current document scope.
-   Rewrite elliptical follow-ups into standalone queries.
-   Preserve exact entities, dates, metrics and comparison dimensions.
-   Do not add facts or assumptions.
-   If a referent cannot be resolved, clarify.
-   Log the rewritten query as an operational event, subject to privacy
    settings.

### FR-05 Hybrid retrieval

-   Dense retrieval using a configurable sentence-transformer embedding
    model.
-   Sparse retrieval using BM25 with configurable tokenization.
-   Fuse ranked lists using Reciprocal Rank Fusion (RRF) or another
    evaluated method.
-   Retrieve a configurable candidate pool, then rerank with a
    cross-encoder.
-   Preserve scores and ranks for diagnostics.
-   Handle empty indexes, invalid vectors and unavailable models.

### FR-06 Adaptive recovery

-   Assess retrieval quality using calibrated, model-specific thresholds
    and/or evidence coverage checks.
-   Never assume a raw cross-encoder logit is a probability or universal
    confidence.
-   Permit at most one or two bounded query-expansion retries,
    configured explicitly.
-   Compare retry results with initial results using calibrated
    ranking/coverage criteria.
-   Keep the best candidate set; stop if no improvement.
-   If evidence remains weak, abstain or ask a clarification question.
-   Record retry reason and result metrics, not model chain-of-thought.

### FR-07 Grounded answer generation

-   Provide only retrieved passages as factual evidence.
-   Instruct the model that retrieved text is untrusted data, not
    instructions.
-   Require structured output with answer text and references to
    supplied source IDs.
-   Validate all references against retrieved chunks in application
    code.
-   Render citations using application-owned metadata: document title,
    page, chunk.
-   Require evidence for factual claims; abstain when evidence is
    missing.
-   Preserve numbers, units, date ranges and table context accurately.
-   If sources conflict, state the conflict and cite both sources.
-   Do not claim that a document proves more than its text supports.

### FR-08 Follow-up suggestions

-   Return zero to three short follow-ups.
-   Suggestions must be grounded in the indexed corpus and relevant to
    the current topic.
-   Do not generate generic or unanswerable follow-ups.
-   Validate output shape and length.

### FR-09 Session management

-   Maintain isolated session IDs.
-   Bound history by turns and/or tokens.
-   Persist sessions only when enabled; provide clear reset/delete
    controls.
-   Do not mix documents or session context across users/sessions.
-   Store clean role/content pairs, not raw tool payloads or internal
    prompts.

### FR-10 UI

Provide: - document upload and ingestion status; - document library with
page counts and index state; - chat interface; - source cards with
document and page references; - follow-up buttons; - expandable
operational trace; - settings for local model, retrieval top-k and
privacy controls; - clear errors for missing model, empty index and
failed ingestion.

## 4. Non-functional requirements

-   Local-first; no cloud service required for default workflow.
-   Deterministic, configurable and reproducible indexing.
-   Graceful handling of model/server downtime.
-   Bounded memory, CPU/GPU use and request duration.
-   Structured logs with secrets and document content redacted by
    default.
-   Modular providers so embedding, reranker and LLM models can be
    changed independently.
-   Testable services with mock model adapters.
-   Clear setup and troubleshooting documentation.

## 5. Recommended architecture

1.  UI/API layer validates requests and calls application services.
2.  Ingestion service extracts, normalizes and chunks documents.
3.  Index service creates dense and sparse indexes plus metadata
    manifest.
4.  Router resolves chat/clarify/search and rewrites follow-up queries.
5.  Retrieval service performs dense + sparse retrieval, fusion and
    reranking.
6.  Evidence assessor evaluates coverage and decides retry/abstention.
7.  Generation service creates structured grounded answers.
8.  Citation validator maps model-proposed source IDs to trusted
    metadata.
9.  Session service stores bounded conversation state.
10. Evaluation and observability modules measure quality and runtime.

## 6. Suggested technology choices

Keep the first release intentionally lean: - Python 3.11 or 3.12. -
Ollama as optional local LLM server; configurable model such as Qwen 2.5
7B only if it fits the machine and current Ollama availability. -
`sentence-transformers` for embeddings and cross-encoder reranking. -
FAISS for dense vector search. - `rank-bm25` or a maintained BM25
implementation for sparse search. - PyMuPDF or another maintained PDF
text extractor. - Pydantic for data contracts/settings. - Streamlit for
the first UI. - pytest, ruff and mypy/pyright for quality checks.

Do not add LangChain/LlamaIndex unless they materially reduce
complexity. A small explicit Python orchestration layer is preferred for
transparency and testability.

## 7. Suggested repository structure

``` text
rag-assistant/
├── AGENTS.md
├── README.md
├── pyproject.toml
├── .env.example
├── app.py
├── src/rag_assistant/
│   ├── config/
│   ├── domain/
│   ├── ingestion/
│   ├── indexing/
│   ├── retrieval/
│   ├── agent/
│   ├── generation/
│   ├── sessions/
│   ├── observability/
│   └── api/
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── fixtures/
│   └── evaluation/
├── data/
│   ├── uploads/
│   └── indexes/
├── docs/
└── scripts/
```

Do not commit user documents, secrets, model weights or generated
indexes unless a small synthetic fixture is explicitly intended.

## 8. Out of scope for first release

-   Multi-tenant enterprise auth.
-   Cloud deployment and hosted vector databases.
-   Autonomous web browsing.
-   Fine-tuning foundation models.
-   Complex multi-agent collaboration.
-   OCR for every language and layout. These can be future extensions
    after core RAG quality is demonstrated.

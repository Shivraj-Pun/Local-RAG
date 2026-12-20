# Architecture Decision Records (ADRs)

## ADR-001: Local-first orchestration without heavy RAG frameworks
- **Status:** Accepted
- **Decision:** Build an explicit, typed Python orchestration layer (`src/rag_assistant/`) with dependency-injected provider Protocols (`LLMProvider`, `EmbeddingProvider`, `RerankerProvider`, `DocumentExtractor`, `OCRProvider`, `VectorStore`). Do not introduce LangChain or LlamaIndex.
- **Rationale:** Matches `docs/PROJECT_SPEC.md` §6 and `docs/ORIGINAL_DESIGN_REVIEW.md`. Ensures transparency, deterministic testing with mock adapters, zero hidden prompts, and easy model swapping.

## ADR-002: Local FAISS + BM25 + JSON/SQLite manifest instead of pgvector/Pinecone
- **Status:** Accepted
- **Decision:** Use FAISS (`IndexFlatIP` on L2-normalized vectors for exact cosine similarity at v1 corpus scale) for dense search, `rank-bm25` (BM25Okapi) with a custom technical-friendly tokenizer for sparse search, and versioned JSON manifests with atomic temp-directory promotion for persistence.
- **Rationale:** The uploaded architecture diagram compares `pgvector vs Pinecone`, while `docs/PROJECT_SPEC.md` §8 explicitly places cloud vector databases out of scope for v1 and mandates a zero-infra local-first workflow. Keeping storage behind a `VectorStore` Protocol preserves a clean migration path to `pgvector` later.

## ADR-003: Application-owned citations and untrusted-context prompt boundaries
- **Status:** Accepted
- **Decision:** Assign short stable `source_id` keys (e.g., `S1`, `S2`, ...) to the exact retrieved chunks passed into generation, delimit chunk text as untrusted data, require structured JSON output referencing `source_id`s, and map validated IDs to application-owned `SourceCitation` objects (`document_id`, `display_name`, `page_number`, `chunk_id`, `quoted_support`). Drop/flag any unknown or out-of-scope IDs.
- **Rationale:** Prevents fabricated citations, page numbers, and prompt-injection spoofing (`AGENTS.md` rules 4–5).

## ADR-004: Calibrated or conservative evidence assessment (no magic logit thresholds)
- **Status:** Accepted
- **Decision:** Do not hard-code universal cross-encoder logit thresholds (such as `-2.5`). Store any calibrated threshold alongside `model_id`, `model_version`, `dataset_hash`, and evaluation report. When uncalibrated, apply conservative evidence-sufficiency checks (score availability, lexical/coverage signals, empty/zero-overlap detection) and prefer abstention over guessing.
- **Rationale:** Raw cross-encoder logits are not probabilities and vary drastically across models (`docs/ORIGINAL_DESIGN_REVIEW.md` §1, `docs/EVALUATION_AND_TESTING.md` §5).

## ADR-005: Cross-platform hardware profile (`auto` → `cuda` / `mps` / `cpu`)
- **Status:** Accepted
- **Decision:** Support configurable compute device selection with automatic detection (`cuda`, `mps`, `cpu`) and mandatory CPU fallback. Design lazy model loading and configurable batch sizes for 16 GB RAM machines (both the RTX 4060 8 GB VRAM profile in `SECURITY_PERFORMANCE.md` and the Apple M5 16 GB unified memory machine observed during audit).
- **Rationale:** Avoids hard-coding CUDA assumptions and keeps memory usage bounded.

## ADR-006: Operational Execution Trace with privacy-by-default redaction
- **Status:** Accepted
- **Decision:** Emit structured `TraceEvent` records containing routing action, retrieval counts, timings, fusion/rerank counts, retry reason category, and citation validation outcome. Never emit chain-of-thought. Redact raw queries, full chunk text, answers, and secrets from logs by default behind an explicit debug flag.
- **Rationale:** Satisfies `AGENTS.md` rules 6 & 9 and `docs/SECURITY_PERFORMANCE.md` §4 & §9.

## ADR-007: Python 3.12 target environment (with 3.11–3.14 compatibility)
- **Status:** Accepted (updated 2026-12-20)
- **Decision:** Recommend Python 3.12 (per `docs/PROJECT_SPEC.md` §6) and declare `requires-python = ">=3.11,<3.15"` in `pyproject.toml`. Avoid version-specific syntax that breaks 3.11 or 3.12.
- **Rationale:** Matches `PROJECT_SPEC.md` §6 while remaining runnable on the Windows host's `Python 3.14.0b2` if a separate 3.12 virtualenv is not provisioned.

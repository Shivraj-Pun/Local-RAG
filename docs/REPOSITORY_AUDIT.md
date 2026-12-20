# Repository Audit — Intelligent Knowledge Retrieval & RAG Assistant

**Audit Date:** 2026-12-19 (initial macOS audit); **2026-12-20** (Windows/RTX 4060 verification addendum)  
**Repository:** `https://github.com/Shivraj-Pun/Local-RAG.git`  
**Local Clone Path:** `C:\Users\shivr\Desktop\RAG\Local-RAG` (previously `/Users/shivrajpun/Desktop/RAG/Local-RAG`)  
**Audit Scope:** Phase 0 baseline audit before writing any application code.

---

## 1. Existing Implementation and Working Components

### Repository state
- The remote GitHub repository (`Shivraj-Pun/Local-RAG`) is **empty** (no commits, no branches, no tags, no source files).
- Prior to Phase 0 documentation placement, the workspace `/Users/shivrajpun/Desktop/RAG` contained only `RAG_Agent_Guidelines/`:
  - `AGENTS.md`
  - `docs/PROJECT_SPEC.md`
  - `docs/IMPLEMENTATION_PLAN.md`
  - `docs/EVALUATION_AND_TESTING.md`
  - `docs/SECURITY_PERFORMANCE.md`
  - `docs/ORIGINAL_DESIGN_REVIEW.md`
- These specification documents have been copied verbatim into `/Users/shivrajpun/Desktop/RAG/Local-RAG/` (`AGENTS.md` and `docs/`) without altering the originals.

### Working components
- **None.** There is currently no `pyproject.toml`, `.env.example`, `.gitignore`, `src/`, `app.py`, `scripts/`, `tests/`, or fixture corpus.
- Git remote `origin` is configured and reachable via HTTPS (`git clone` succeeded).

---

## 2. Missing Functionality Against Project Specification

Every functional and non-functional requirement in `docs/PROJECT_SPEC.md` is currently unimplemented:

| Requirement | Status | Gap Summary |
|---|---|---|
| **FR-01 Document ingestion** | Missing | No PDF validator (magic bytes, MIME, size, page count, encryption), page-level extractor, scanned-page detector, conservative normalizer, content hashing, duplicate detection, or safe local file storage. |
| **FR-02 Chunking and indexing** | Missing | No token/character chunker with overlap and page/heading/table preservation, no batched embedding pipeline, no FAISS dense index, no BM25 sparse index, no manifest/versioning/fingerprint persistence, no atomic index promotion or stale-index rebuild. |
| **FR-03 Conversational routing** | Missing | No `chat`/`clarify`/`search` router with strict Pydantic schema validation or deterministic safe fallback. |
| **FR-04 Contextual query rewriting** | Missing | No history-aware standalone query rewriter preserving exact entities/dates/metrics without hallucinating facts. |
| **FR-05 Hybrid retrieval** | Missing | No dense retriever, no configurable BM25 tokenizer/retriever, no RRF fusion, no cross-encoder reranker, no document-scope filtering, no rank/score preservation. |
| **FR-06 Adaptive recovery** | Missing | No evidence-sufficiency assessor, no calibrated threshold support, no bounded query-expansion retry loop (max 1–2), no best-candidate retention/comparison, no abstention policy. |
| **FR-07 Grounded answer generation** | Missing | No untrusted-context prompt delimiter, no strict JSON output schema, no single bounded JSON repair attempt, no application-owned citation validator mapping source IDs to trusted metadata, no conflict reporting. |
| **FR-08 Follow-up suggestions** | Missing | No validated 0–3 corpus-grounded follow-up generator. |
| **FR-09 Session management** | Missing | No isolated session IDs, bounded turn/token history, optional persistence, or reset/delete controls. |
| **FR-10 UI** | Missing | No Streamlit UI (`app.py`) for uploads, document library, chat, source cards, follow-up buttons, expandable operational trace, settings, privacy controls, or error states. |
| **Observability & logging** | Missing | No structured operational `TraceEvent` emitter or secret/content-redacting logger. |
| **Evaluation & benchmarking** | Missing | No labelled 30–50 question fixture corpus, no Recall@k/MRR/nDCG/context precision/recall harness, no dense vs BM25 vs hybrid vs hybrid+reranker comparison, no threshold calibration script, no latency/memory benchmark. |
| **Config & packaging** | Missing | No `pyproject.toml`, `.env.example`, `.gitignore`, `README.md`, or provider protocol interfaces. |

### Reconciliation with supplied reference diagram
The uploaded architecture diagram illustrates:
- **Ingestion:** Documents → Chunk + embed (512 tok, 64 overlap) → Vector store (`pgvector vs Pinecone`) → Metadata index (source, date, access control).
- **Query:** User query → Hybrid search (dense + BM25 + RRF) → Re-rank (top-20 → top-5) → Augment prompt (chunks + citations).
- **Generation:** LLM call → Response + sources (with citation grounding) → User (with groundedness check).
- **Observability layer:** log query, retrieved chunks, latency, cost per query, groundedness score.

Reconciliation with `docs/PROJECT_SPEC.md` and `AGENTS.md`:
- **Kept:** 512-token / 64-overlap default chunking concept (configurable), hybrid search (dense + BM25 + RRF), reranking (configurable top-20 → top-5), prompt augmentation with source IDs, citation grounding/groundedness checks, and the observability layer (latency, counts, stages, groundedness metrics, local/API cost metadata where applicable).
- **Adapted per spec:**
  - `pgvector` / `Pinecone` are **out of scope for the first local-first release** (`PROJECT_SPEC.md` §6, §8). We will use local **FAISS** + **SQLite/JSON metadata manifest** behind a vector-store interface so `pgvector`/hosted backends can be added later without changing orchestration code.
  - Access control is out of scope for multi-tenant enterprise auth in v1; we use **local session and document-scope isolation**.
  - Raw retrieved chunk text and raw queries are **redacted by default** in persistent logs (configurable opt-in for local debugging per `SECURITY_PERFORMANCE.md` §4, §9).
  - Groundedness score is computed deterministically/conservatively (citation coverage & optional judge/eval script) rather than trusting an uncalibrated LLM logit.

---

## 3. Architectural Weaknesses and Technical Debt

Because no code exists yet, there is no legacy code debt inside the repo. However, the following **specification-level and design-level risks** (also summarized in `docs/ORIGINAL_DESIGN_REVIEW.md`) must be prevented from day one:

1. **Uncalibrated reranker thresholds:** Never hard-code a magic threshold (e.g., `-2.5`). Store thresholds with model ID/version + calibration report; default to conservative evidence-sufficiency checks until calibrated.
2. **Unbounded retries and poor stop criteria:** Retry count must be explicitly capped (default `1`, max `2`), and retry results must be compared to initial results so worse candidates never replace better ones.
3. **LLM-owned citations:** Never let raw `[1]`/`[2]` labels or LLM-generated page numbers become truth. Bind every `SourceCitation` to application-owned chunk/document metadata in the current retrieved scope.
4. **Unsafe JSON fallback:** Never display raw malformed JSON to users. Enforce strict Pydantic parsing, allow at most one bounded repair call, and return a typed safe error if still invalid.
5. **Naive BM25 tokenization:** Avoid `query.lower().split()`; use a configurable regex/alphanumeric tokenizer preserving hyphenated terms, acronyms, identifiers, and numeric tokens.
6. **Process-local conversation state:** Avoid `self.history` on a singleton agent; enforce explicit `session_id` isolation, bounded turn/token history, and opt-in persistence.
7. **Non-deterministic router output:** Validate router output strictly; default deterministically to `search` (except obvious greetings/help) on malformed output.
8. **Prompt-injection & untrusted filenames:** Delimit retrieved text as untrusted data, sanitize/escape display names, and never use uploaded filenames on the filesystem.
9. **Partial/corrupt index corruption:** Use content hashes, config fingerprints, schema versions, atomic writes to temp dirs, and promotion only after integrity checks pass.
10. **Leaking private reasoning:** Rename any "reasoning trace" to **Execution Trace / Retrieval Trace** with operational events only.
11. **Missing evaluation discipline:** Do not claim reranking or retrieval gains without running the exact comparison on a version-controlled benchmark.

---

## 4. Dependency and Hardware Compatibility

### Observed local machine environment (measured 2026-12-19)

| Property | Measured Value | Notes |
|---|---|---|
| OS | macOS 26.6.2 (Build 25G83) | Darwin `arm64` |
| Chip / CPU | Apple M5, 10 physical / 10 logical cores | No NVIDIA CUDA GPU on this machine |
| Memory | 16 GiB (17,179,869,184 bytes) unified memory | Shared between OS, CPU, MPS/Metal GPU, and models |
| Free Disk | 145 GiB available (460 GiB total) | Ample for venv + modest local models |
| Python | `/usr/bin/python3` **Python 3.9.6** | **Below spec requirement (Python 3.11 or 3.12)** |
| `uv` | Not installed | — |
| `ollama` | Not installed | Local LLM server optional/configurable; core tests must work with mock adapter |
| `git` / `gh` / `brew` | `git`, `gh 2.99.0`, `brew` present | Homebrew sandbox lock prevents un-elevated installs |
| `node` / `npm` | Installed at `/usr/local/bin/` | Not needed for Python/Streamlit stack |

### Hardware discrepancy vs `docs/SECURITY_PERFORMANCE.md` §7
- `SECURITY_PERFORMANCE.md` notes a target dev machine of **RTX 4060 8 GB VRAM / 16 GB system RAM**.
- The **current machine** is an **Apple M5 (arm64) with 16 GB unified memory** (no CUDA; PyTorch MPS is potentially available on Apple Silicon).
- **Mitigation:** Device selection must be configurable (`auto` → `cuda` → `mps` → `cpu`, with explicit `cpu` fallback always tested). Never assume CUDA or concurrent loading of large models. Avoid loading heavy embedding, reranker, and LLM weights simultaneously without measuring memory.

### Python 3.9.6 packages currently installed (system interpreter)
Installed: `pdfplumber 0.11.8`, `PyPDF2 3.0.1`, `pypdfium2 5.13.0`, `pdfminer.six 20251107`, `python-docx 1.2.0`, `pillow 11.3.0`, `PyYAML 6.0.3`, `Markdown 3.9`, `cryptography 50.0.0`, `typing_extensions 4.15.0`.  
**Missing critical dependencies:** `pydantic`, `pydantic-settings`, `numpy`, `faiss-cpu`, `rank-bm25`, `sentence-transformers`, `torch`, `pymupdf`, `httpx`, `streamlit`, `pytest`, `pytest-cov`, `ruff`, `mypy`.

### Compatibility risk
- **Python 3.9.6 is EOL and incompatible** with modern Pydantic v2 typing ergonomics (`X | Y` union syntax without future imports, `StrEnum`, `tomllib`) and `PROJECT_SPEC.md` §6 (Python 3.11 or 3.12).
- Installing **Python 3.12** (e.g., via Homebrew `python@3.12` or `uv`) and creating an isolated `.venv` is strongly recommended before Phase 1.

### Current Windows development machine addendum (measured 2026-12-20)

| Property | Measured Value | Notes |
|---|---|---|
| OS | Windows (`Microsoft Windows NT 10.0.26200.0`) | `amd64`, PowerShell 5.1 |
| CPU | 16 logical processors | — |
| GPU (dGPU) | `NVIDIA GeForce RTX 4060 Laptop GPU` | 8188 MiB total VRAM, 7956 MiB free, Driver `616.56`. **Do not use dGPU without explicit user confirmation.** |
| RAM | 16.79 GB total / **3.39 GB available** at audit time | Constrained free memory at baseline; keep tests/models lean and lazy-loaded |
| Disk (`C:`) | 482.37 GB total / 124.96 GB free | Ample for venv + modest models |
| Python on PATH | `Python 3.14.0b2` (`C:\Users\shivr\AppData\Local\Programs\Python\Python314\python.exe`) | **Pre-release beta**, newer than `PROJECT_SPEC.md` §6 target (3.11 or 3.12). `C:\Users\shivr\anaconda3` exists (contains env `ds_gpu`), but `anaconda3\python.exe` returned Access Denied in sandbox. |
| PyTorch (in Python 3.14) | `torch 2.9.1+cpu` (`cuda_version=None`) | CPU-only build; matches policy of not touching dGPU unless approved |
| Installed RAG-relevant pkgs (Python 3.14) | `faiss-cpu 1.15.1`, `sentence-transformers 6.1.0`, `transformers 5.17.0`, `tokenizers 0.23.2`, `huggingface_hub 1.33.0`, `streamlit 1.53.1`, `httpx 0.28.1`, `numpy 2.4.2`, `scipy 1.17.1`, `scikit-learn 1.8.0`, `python-dotenv 1.2.2`, `pillow 11.3.0`, `pytesseract 0.3.13`, `cryptography 46.0.5`, `psutil 7.2.2`, `tenacity 9.1.2`, `PyYAML 6.0.3`, `jsonschema 4.26.0`, `rich 15.0.0`, `safetensors 0.8.0` | Already present in Python 3.14 environment |
| Missing required pkgs (Python 3.14) | `pydantic`, `pydantic-settings`, `rank-bm25`, `pymupdf` (`fitz`), `pytest`, `pytest-cov`, `ruff`, `mypy`, `uv` | Need installation (or a dedicated Python 3.12 venv) before tests/lint/PDF extraction can run |
| Ollama | `ollama` CLI not found on PATH; `C:\Users\shivr\AppData\Local\Programs\Ollama\ollama.exe` absent; `C:\Users\shivr\.ollama\models` exists but returned no manifests | Treat Ollama as optional/configurable HTTP adapter; core workflow and tests run with mock adapter until Ollama is installed/configured |
| Cached HF models | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Available locally in `C:\Users\shivr\.cache\huggingface\hub` |
| Git state | Branch `main`, **no commits yet**; `AGENTS.md` and `docs/` untracked; remote `origin` = `https://github.com/Shivraj-Pun/Local-RAG.git` | Guideline files in `Local-RAG/` verified SHA-256 identical to `RAG_Agent_Guidelines/` |

---

## 5. Existing Tests and Coverage

- **Existing test files:** `0`
- **Tests executed:** `0`
- **Coverage:** `0%` (N/A — no source code or test harness exists yet)
- **Baseline test report:** Not applicable beyond confirming the repository contains no runnable code or tests.

---

## 6. Agreed Package Structure

Following `docs/PROJECT_SPEC.md` §7 and `AGENTS.md` architecture boundaries:

```text
Local-RAG/
├── AGENTS.md
├── README.md
├── pyproject.toml
├── .env.example
├── .gitignore
├── app.py                          # Streamlit UI entrypoint (calls application services only)
├── src/rag_assistant/
│   ├── __init__.py
│   ├── config/                     # Typed Pydantic Settings & env loading
│   ├── domain/                     # Domain models, errors, provider Protocols/ABCs
│   ├── ingestion/                  # File validation, PDF extraction, OCR hook, normalization, hashing
│   ├── indexing/                   # Chunking, embeddings, FAISS dense, BM25 sparse, atomic manifest store
│   ├── retrieval/                  # Dense/sparse search, RRF fusion, reranker, evidence assessor
│   ├── agent/                      # Router, query rewriter, bounded recovery, orchestrator
│   ├── generation/                 # Untrusted-context prompts, JSON parser/repair, citation & follow-up validator
│   ├── sessions/                   # Isolated session manager, bounded history, optional persistence
│   ├── observability/              # TraceEvent collector & redacted structured logging
│   ├── evaluation/                 # Metrics (Recall@k, MRR, nDCG, context P/R), benchmark runner, calibration
│   └── api/                        # Application service facade called by UI/CLI/scripts
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── security/
│   ├── evaluation/
│   └── fixtures/                   # Synthetic PDFs (paragraphs, tables, blank, scanned, prompt-injection)
├── data/                           # Gitignored runtime uploads, indexes, sessions
├── docs/
└── scripts/                        # Benchmark, evaluation, sample fixture generation helpers
```

---

## 7. Phased Implementation Plan

1. **Phase 0 — Repository audit and baseline** *(Complete)*
   - Clone repo, read `AGENTS.md` and all `docs/*.md`, copy guidelines, record hardware/dependency audit, write ADRs, agree package structure.
2. **Phase 1 — Contracts and configuration**
   - Provision Python 3.11/3.12 virtualenv and dev tooling (`pytest`, `ruff`, `mypy`).
   - Add `pyproject.toml`, `.gitignore`, `.env.example`, Pydantic settings, domain schemas (`DocumentRecord`, `ChunkRecord`, `RetrievalResult`, `SourceCitation`, `AgentResponse`, `TraceEvent`), structured errors, and provider Protocols.
   - Unit tests for defaults, validation failures, schemas, and log redaction.
3. **Phase 2 — PDF ingestion**
   - Magic-byte/MIME/extension/size/page validation, safe internal filenames, path-traversal/symlink prevention, encrypted/malformed PDF handling, page-level extraction (PyMuPDF primary + fallback option), scanned-page detection + optional OCR Protocol, conservative normalization preserving tables/numbers/headings, SHA-256 content hash, duplicate detection.
   - Synthetic PDF fixtures + unit and security tests.
4. **Phase 3 — Chunking and persistent indexing**
   - Configurable token/char chunker (default 512 tokens, 64 overlap) keeping table rows/headings intact where possible, stable chunk IDs, batched embedder interface + sentence-transformers adapter + deterministic test embedder, FAISS dense index, BM25 sparse index (configurable tokenizer), versioned manifest, atomic temp-dir write + promotion, stale/corrupt index detection and rebuild, document deletion.
   - Unit and integration tests including reload equivalence and no-re-embed invariance.
5. **Phase 4 — Retrieval pipeline**
   - Dense + sparse candidate retrieval, document-scope filters, deterministic RRF fusion with tie-breaking, cross-encoder reranker interface + adapter + mock, full score/rank preservation, empty/missing-match edge cases.
   - Unit tests + evaluation metric functions (`Recall@k`, `MRR`, `nDCG@k`, context precision/recall).
6. **Phase 5 — Conversational agent and sessions**
   - Isolated session manager with bounded turn/token history and opt-in persistence + delete/reset.
   - Strict `chat`/`clarify`/`search` router with deterministic fallback, context-aware query rewriter, evidence-sufficiency assessor (no hard-coded universal logit thresholds), bounded query-expansion retry (max 1–2) retaining the best candidate set.
   - Multi-turn, ambiguity, greeting, unanswerable, and retry-bound tests.
7. **Phase 6 — Grounded generation and citations**
   - Untrusted-context delimited prompt builder, strict JSON output schema, max 1 bounded JSON repair attempt, application-owned citation validator (reject/strip unknown source IDs, verify session/retrieved scope), conflict surfacing, validated 0–3 follow-up suggestions, Ollama HTTP client adapter with bounded timeouts/retries + mock LLM adapter.
   - Unit, integration, and prompt-injection security tests.
8. **Phase 7 — UI and operational visibility**
   - Thin Streamlit UI (`app.py`) calling the `api` service facade: upload & ingestion status, document library, chat, source cards with document/page/excerpt, follow-up buttons, expandable **Execution Trace**, settings (model, top-k, privacy toggles), session/doc reset/delete, and clear empty/loading/error states.
9. **Phase 8 — Evaluation, hardening and release**
   - 30–50 question version-controlled synthetic benchmark covering all 10 required question categories.
   - Run dense-only vs BM25-only vs hybrid vs hybrid+reranker comparison, threshold calibration analysis (with honest reporting when using synthetic/local models), latency/memory benchmark on Apple M5 16 GB, security regression pass, complete `README.md` setup/troubleshooting/demo guide.

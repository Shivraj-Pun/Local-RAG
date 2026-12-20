# Intelligent Knowledge Retrieval & RAG Assistant (Local-RAG)

A local-first, conversational Retrieval-Augmented Generation (RAG) assistant for searching user-provided PDF documents with hybrid retrieval (FAISS + BM25 + RRF), optional cross-encoder reranking, bounded adaptive recovery, application-owned page citations, and operational execution traces.

> **Status:** Core architecture implemented and tested end-to-end with offline mock adapters. Live local LLM generation supports Ollama when installed. See [docs/REPOSITORY_AUDIT.md](docs/REPOSITORY_AUDIT.md) and [docs/ARCHITECTURE_DECISIONS.md](docs/ARCHITECTURE_DECISIONS.md) for design decisions and hardware notes.

## Architecture

```text
app.py (thin Streamlit UI)
  └── rag_assistant.api.RAGApplicationService
        ├── ingestion      (validation, PyMuPDF extraction, scan/OCR hook, normalization, SHA-256 dedup)
        ├── indexing       (page-scoped chunking, technical tokenization, FAISS, BM25 JSON, atomic manifest)
        ├── retrieval      (dense + sparse + RRF fusion + optional cross-encoder + evidence assessor)
        ├── agent          (chat/clarify/search router, pronoun rewrite, bounded query expansion)
        ├── generation     (untrusted-context prompts, strict JSON + 1 repair, citation & follow-up validator)
        ├── sessions       (isolated bounded turn/token sessions, opt-in JSON persistence)
        ├── observability  (structured JSON redacted logging & operational TraceEvent collector)
        └── evaluation     (36-question synthetic corpus, Recall@k/MRR/nDCG/Context P/R, calibration helper)
```

Key guarantees:
- **Application-owned citations:** LLM proposes `[S#]` IDs only; application code verifies scope and maps metadata (`document_id`, `display_name`, `page_number`, `chunk_id`, exact substring excerpt).
- **Untrusted document boundary:** Retrieved text is wrapped in `<untrusted_context>` delimiters with explicit prompt-injection defense policy.
- **No magic reranker thresholds:** Uncalibrated mode uses conservative evidence coverage checks; calibrated thresholds require matching `CalibrationMetadata` JSON.
- **No hidden chain-of-thought:** Expandable **Execution Trace** exposes operational events, counts, timings, retries, and validated source IDs only.
- **No pickle:** Sparse BM25 index, manifests, registries, and optional sessions are stored as JSON with atomic temp-file promotion.

## Setup (Python 3.12 recommended)

```powershell
# 1. Create and activate virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install core + dev tooling
python -m pip install -e ".[dev]"

# Optional: install sentence-transformers + torch for real semantic embeddings/reranking
python -m pip install -e ".[ml]"

# 3. Configure environment (defaults to CPU and redacted logs)
Copy-Item .env.example .env
```

On macOS/Linux:
```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
cp .env.example .env
```

### Optional local LLM (Ollama)

Install Ollama from https://ollama.com, then pull a model that fits your machine (for 8 GB VRAM / 16 GB RAM, start with a small quantized model):

```bash
ollama pull qwen2.5:3b
```

Without Ollama, switch `LLM_PROVIDER=mock` in `.env` or the UI sidebar to test the full upload → index → retrieve → cite → trace workflow offline.

## Running the UI

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Running tests, lint, and type checks

```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m ruff check src tests scripts app.py
.\.venv\Scripts\python.exe -m mypy src/rag_assistant
```

## Running the evaluation benchmark

Offline deterministic baseline (zero ML weights or GPU):
```powershell
.\.venv\Scripts\python.exe scripts/run_evaluation.py --embedder mock --reranker mock --device cpu
```

Real `sentence-transformers` + `cross-encoder` benchmark (requires `.[ml]`):
```powershell
.\.venv\Scripts\python.exe scripts/run_evaluation.py --embedder sentence_transformers --reranker cross_encoder --device cuda
```

## Demo Scenarios

1. Upload `helios_annual_report.pdf` (or generate the 3 synthetic PDFs via `materialize_benchmark_corpus`).
2. Click **Ingest & Index Uploads** and confirm page counts and `indexed` status.
3. Ask: `"What was Q4 2025 Revenue in the quarterly metrics table?"` — inspect the cited page card (`Page 2`).
4. Ask a contextual follow-up: `"What about its latency?"` — confirm query rewrite in **Execution Trace**.
5. Ask an ambiguous prompt: `"Compare them"` — observe single focused clarification question.
6. Ask an unanswerable question: `"What is the boiling point of liquid nitrogen on Mars?"` — observe safe abstention.
7. Expand **Execution Trace** to inspect routing, retrieval counts, timings, retries, and validated source IDs.

## Troubleshooting

- **Python 3.14 beta error with Pydantic:** Use Python 3.11 or 3.12 (`py -3.12 -m venv .venv`).
- **Ollama unreachable:** Verify `ollama serve` is running at `OLLAMA_BASE_URL` or select `mock` provider in the sidebar.
- **Incompatible or corrupt index warning:** Click **Rebuild Index from Scratch** after changing embedding models or chunking settings.
- **Scanned PDFs report `partial_ocr_needed`:** Wire an optional `OCRProvider` implementation when creating `PyMuPDFExtractor` (e.g., `pytesseract` adapter).

## Documentation

- [AGENTS.md](AGENTS.md)
- [docs/PROJECT_SPEC.md](docs/PROJECT_SPEC.md)
- [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md)
- [docs/EVALUATION_AND_TESTING.md](docs/EVALUATION_AND_TESTING.md)
- [docs/SECURITY_PERFORMANCE.md](docs/SECURITY_PERFORMANCE.md)
- [docs/ORIGINAL_DESIGN_REVIEW.md](docs/ORIGINAL_DESIGN_REVIEW.md)
- [docs/ARCHITECTURE_DECISIONS.md](docs/ARCHITECTURE_DECISIONS.md)
- [docs/REPOSITORY_AUDIT.md](docs/REPOSITORY_AUDIT.md)

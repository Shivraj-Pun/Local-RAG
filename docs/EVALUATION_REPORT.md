# Evaluation Report — Local-RAG Assistant

**Date:** 2026-12-20  
**Environment:** Windows 11 (`Windows-11-10.0.26200-SP0`), Python `3.12.10`  
**Hardware:** 16 logical CPUs, 16.79 GB RAM, NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB VRAM; used by Ollama for `qwen2.5:3b`, while PyTorch embeddings/reranking ran on `cpu` via `torch 2.16.0+cpu`)  
**Corpus:** Version-controlled synthetic 3-PDF fixture corpus (`src/rag_assistant/evaluation/corpus.py`):
- `helios_annual_report.pdf` (3 pages: summary, Q3/Q4 metrics table, architecture/SLA)
- `atlas_security_manual.pdf` (3 pages: governance, incident SLAs, adversarial prompt-injection fixture)
- `external_audit_2025.pdf` (2 pages: conflicting `$14.5M` vs `$14.8M` revenue finding, hardware notes)
- Total indexed chunks: **8** (`chunk_size_tokens=256`, `chunk_overlap_tokens=32`)
- Labelled benchmark questions: **36** (`tests/evaluation/benchmark_questions.json`)

---

## 1. Real ML Retrieval Comparison (`sentence-transformers` + `cross-encoder`)

Models used:
- Embedder: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (`device=cpu`)
- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2` (`device=cpu`)
- Sample size: **27** single-turn answerable questions (`k=5`)

| Mode | Recall@5 | MRR@5 | nDCG@5 | Context Precision@5 | Avg Latency (ms) | p95 Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `dense` | 1.0000 | 0.9630 | 0.9592 | 0.2370 | 78.950 | 92.186 |
| `sparse` | 1.0000 | 0.9753 | 0.9694 | 0.3111 | 0.445 | 0.652 |
| `hybrid` | 1.0000 | 0.9630 | 0.9592 | 0.2370 | 72.368 | 84.052 |
| `hybrid_rerank` | 1.0000 | **1.0000** | **0.9895** | 0.2370 | 1076.315 | 442.221 |

*Timing note:* Ingestion took `450.26 ms`; initial model-loaded index build took `38002.86 ms` (includes cold model load). In `hybrid_rerank`, avg exceeds p95 because the very first query incurred cold cross-encoder initialization.

### Empirical Cross-Encoder Calibration (`ms-marco-MiniLM-L-6-v2`, 216 pairs)
- Relevant (`n=32`): min `-9.5962`, median `+5.8292`
- Irrelevant (`n=184`): max `+3.9810`, median `-11.3487`
- Best F1 on this synthetic benchmark: **`0.8710`** at threshold **`+2.5278`** (precision `0.9000`, recall `0.8438`)
- **Validation of ADR-004:** A hard-coded threshold such as `-2.5` does not match this model's logit distribution. The threshold is **not** hard-coded in production.

---

## 2. Offline Deterministic Baseline Comparison (`mock`)

Models used: `deterministic-hash-v1` + `mock-lexical-reranker-v1` + `MockLLMProvider` (`n=27`, `k=5`):

| Mode | Recall@5 | MRR@5 | nDCG@5 | Context Precision@5 | Avg Latency (ms) | p95 Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `dense` | 1.0000 | 0.9815 | 0.9750 | 0.2370 | 0.186 | 0.262 |
| `sparse` | 1.0000 | 0.9753 | 0.9694 | 0.3111 | 0.191 | 0.268 |
| `hybrid` | 1.0000 | 0.9630 | 0.9674 | 0.2370 | 0.397 | 0.548 |
| `hybrid_rerank` | 1.0000 | 0.9815 | 0.9758 | 0.2370 | 1.252 | 1.348 |

---

## 3. Live End-to-End Verification (Ollama `qwen2.5:3b` + Tesseract 5.4.0)

Executed against real `sentence-transformers`, `cross-encoder`, `Ollama 0.40.25` (`qwen2.5:3b`, 1.9 GB quantized), and `Tesseract OCR 5.4.0`:

| Check | Result | Measured Latency |
|---|---|---:|
| Conflicting revenue across 2 PDFs (`R1`) | `answered`, cited `helios_annual_report.pdf` p2 & `external_audit_2025.pdf` p1, reported both `$14.8M` and `$14.5M` (deferred billing) | 5,910.5 ms |
| Entity-overlapping unanswerable (`q33`, *capital of Iceland*) | `abstained`, `0` citations | 1,864.8 ms |
| Multi-turn turn 1 (`MT1`: Helios uptime) | `answered`, cited `helios_annual_report.pdf` p1 (`99.4%`) | — |
| Multi-turn turn 2 (`MT2`: *"What about its latency?"*) | `answered`, cited `helios_annual_report.pdf` p1 (`42 ms`) | — |
| Real OCR on scanned image PDF | `ocr_applied=True`, extracted `'INVOICE TOTAL 450 USD'` | — |

*Cold-start note:* The very first Ollama query timed out at the original `60s` default while loading `qwen2.5:3b` into memory; default `llm_timeout_seconds` was increased to `120.0` in `config/settings.py` and `.env.example`.

---

## 4. Test, Lint, and Type-Check Results

- `pytest -q`: **47 passed** (unit, integration, security, OCR unavailability guard, and 36-question benchmark)
- `ruff check src tests scripts app.py`: **All checks passed**
- `mypy src/rag_assistant`: **Success: no issues found in 45 source files**

## 5. Honest Limitations

1. **Small synthetic corpus:** 3 PDFs / 8 pages / 36 questions is a regression baseline, not a statistically strong benchmark of noisy multi-hundred-page real-world PDFs.
2. **Full 36-question LLM-as-generator pass not yet run:** Live `qwen2.5:3b` was verified on 4 key scenarios (conflict, `q33` abstention, multi-turn turn 1 & 2); full 36-question human-reviewed faithfulness evaluation remains future work.
3. **Inline comma-grouped citation tags:** When an LLM emits `[S2, S1]` instead of `[S2] [S1]`, both source IDs are still validated and rendered in **Sources** cards via `source_ids`, though inline tag stripping handles single `[S#]` tokens.
4. **CPU PyTorch wheel:** `.venv` currently runs `torch 2.16.0+cpu` (fast enough for MiniLM on small corpora); Ollama handles GPU-accelerated LLM inference separately.

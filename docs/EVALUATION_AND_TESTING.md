# Evaluation, Testing and Release Gates

## 1. Why evaluation is mandatory

A RAG system can produce fluent but unsupported answers. Demonstrate
quality using a repeatable evaluation set rather than relying on a few
successful demos.

## 2. Build a small labelled benchmark

Create a version-controlled synthetic or public-domain fixture corpus.
Do not include private documents. For each question record: -
question; - relevant document IDs and page numbers; - expected
evidence/chunk IDs where practical; - answerability (`answerable`,
`unanswerable`, `ambiguous`); - key facts expected; - whether a
follow-up depends on conversation history.

Include: 1. Direct fact lookup. 2. Numeric/table lookup. 3. Multi-hop
question across pages. 4. Cross-document comparison. 5.
Synonym/paraphrase query. 6. Follow-up with pronouns. 7. Ambiguous
question. 8. Unanswerable question. 9. Conflicting source documents. 10.
Prompt-injection text embedded in a document.

Start with at least 30-50 carefully labelled questions; expand as
regressions are found. Report sample size and corpus composition.

## 3. Retrieval metrics

Measure: - Recall@k: whether relevant evidence appears in top k. - MRR:
reciprocal rank of first relevant result. - nDCG@k: ranking quality when
graded relevance labels exist. - Context precision: proportion of
retrieved context judged relevant. - Context recall: proportion of
required evidence retrieved.

Compare: - dense-only; - BM25-only; - hybrid fusion; - hybrid plus
reranker.

Do not claim the reranker improves retrieval unless measured on the same
benchmark.

## 4. Answer metrics

Evaluate: - faithfulness/groundedness: claims supported by retrieved
evidence; - answer relevance: response addresses the question; -
citation precision: cited passages support the associated claims; -
citation validity: all citation IDs/pages exist; - abstention quality:
unanswerable questions are not answered by guessing; - numeric fidelity:
figures, dates, units and comparisons are correct.

Use human review for a representative sample. LLM-as-judge can assist
triage but must not be the sole proof of correctness.

## 5. Threshold calibration

-   Cross-encoder outputs are model-specific ranking scores, not
    universal probabilities.
-   Never use a copied threshold such as -2.5 as a general confidence
    rule.
-   Plot score distributions for relevant and irrelevant pairs from the
    evaluation set.
-   Select thresholds based on desired precision/recall and the cost of
    false answers.
-   Store threshold with the model/version and evaluation report.
-   If no reliable calibration data exists, use conservative evidence
    checks and abstain rather than pretending a threshold is calibrated.

## 6. Required tests

### Unit tests

-   text normalization and chunk boundaries;
-   metadata/page propagation;
-   content hashing and duplicate detection;
-   RRF fusion;
-   empty index and missing model behaviour;
-   schema validation and malformed JSON;
-   citation validation;
-   bounded history and retry policy;
-   configuration validation.

### Integration tests

-   ingest PDF → index → retrieve → answer → validate citations;
-   save index → restart → reload → search;
-   multi-turn follow-up query;
-   document deletion and index refresh;
-   Ollama unavailable / timeout;
-   embedding or reranker unavailable;
-   malformed PDF and scanned PDF behaviour.

### Security tests

-   prompt injection in retrieved content;
-   path traversal and malicious filenames;
-   oversized uploads and decompression/resource exhaustion;
-   cross-session document leakage;
-   log redaction and secret handling;
-   invalid citation/source ID injection.

## 7. Performance tests

Measure on the target machine: - ingestion time per page; - embedding
throughput; - index build and reload time; - retrieval and reranking
latency; - LLM generation latency; - peak RAM and VRAM; - cold-start
versus warm-start latency.

Record hardware, OS, model quantization, model versions, corpus size and
settings. Avoid universal performance claims.

## 8. Release gates

Release only if: - all unit and integration tests pass; - no critical
security issue remains; - citations are validated in application code; -
unanswerable questions reliably abstain on benchmark cases; - retrieval
comparisons are reported; - resource usage is acceptable on target
hardware; - setup and troubleshooting instructions are reproducible.

## 9. Demo scenarios

Prepare a repeatable demo: 1. Upload a sample report. 2. Ask a direct
question and open its cited page. 3. Ask a contextual follow-up. 4. Ask
an ambiguous question and answer the clarification. 5. Ask an
unanswerable question and demonstrate abstention. 6. Ask a synonym-heavy
query and show retrieval retry if triggered. 7. Open the operational
trace and explain stages, timings and evidence IDs.

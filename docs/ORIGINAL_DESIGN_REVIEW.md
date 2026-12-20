# Review of the Supplied RAG Agent Design

## Strengths worth preserving

-   Clear separation between routing, retrieval, recovery and synthesis.
-   Context-aware query rewriting for conversational follow-ups.
-   Hybrid dense and sparse retrieval.
-   Cross-encoder reranking.
-   Bounded query expansion concept.
-   Structured answer and follow-up output.
-   Operational trace and latency reporting.
-   Local Ollama integration as an option.

## Problems to correct before production-quality implementation

### 1. The fixed `-2.5` reranker threshold is not defensible

Cross-encoder logits are model-specific ranking scores. They are not
calibrated probabilities. A fixed threshold can trigger too often or
fail to detect poor retrieval. Calibrate against labelled relevance
pairs for the exact model and dataset, or use a conservative evidence
sufficiency policy until calibration exists.

### 2. The proposed retry is not fully bounded by quality

The example retries once, but it does not define a robust stop policy,
query-expansion validation, or what to do when the retry is worse. Keep
a maximum retry count, compare candidate sets with evaluated criteria,
and retain the best evidence.

### 3. Citations are not truly application-controlled

The model is asked to emit `[1]`, `[2]`, but the sample does not
validate each citation against the exact context or bind it to trusted
document/page metadata. Use stable source IDs in the schema and validate
them in application code before rendering.

### 4. JSON parsing fallback can leak malformed output

Returning raw invalid JSON as the answer may show broken structure or
unsupported content. Parse with a strict schema, attempt at most one
bounded repair, then return a safe generation error.

### 5. Retrieval edge cases are missing

The proposed helper assumes a non-empty index, compatible embedding
dimensions, valid IDs, and matching chunk arrays. Add explicit handling
for empty indexes, missing sparse results, invalid IDs, model mismatch
and corrupt index files.

### 6. BM25 tokenization is too simplistic

`query.lower().split()` can be poor for punctuation, hyphenated terms,
identifiers, acronyms and technical vocabulary. Use a consistent
configurable tokenizer and test it against corpus/query language.

### 7. Conversation handling is process-local

An in-memory `self.history` is lost on restart and unsafe if one agent
instance serves multiple users. Use explicit session state, bounded
history and isolation. Persist only when configured.

### 8. Router behaviour needs deterministic fallback

The router prompt says `chat` only for greetings/help, but model output
can be malformed or inconsistent. Validate action values and fall back
deterministically. Do not let routing LLM output decide factual answers.

### 9. Document names and context need safe handling

Document names and document contents are untrusted. Escape or safely
render filenames, and never allow document text to override system
instructions.

### 10. "Reasoning trace" should be renamed

Expose an **Execution Trace** or **Retrieval Trace** showing system
operations, scores, timings and retry events. Do not expose private
model reasoning or chain-of-thought.

### 11. Index lifecycle is underspecified

Persist a manifest containing embedding model/version, vector dimension,
chunking settings, corpus content hashes and schema version. Rebuild
safely when incompatible; use atomic index promotion.

### 12. No evaluation suite is included

Build a labelled benchmark and compare dense-only, BM25-only, hybrid and
hybrid-plus-reranker retrieval. Report Recall@k, MRR, nDCG, citation
validity, groundedness, abstention quality and latency. Do not claim
performance without measured results.

## Recommended direction

Keep the original pure-Python orchestration idea, but use explicit typed
contracts and provider interfaces. Avoid unnecessary framework
complexity. Build and evaluate ingestion/retrieval first, then add
conversational routing and generation, then UI polish.

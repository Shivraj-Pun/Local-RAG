# Implementation Plan and Agent Work Breakdown

## Operating principle

Implement in vertical slices. Do not build the UI first and leave
retrieval quality untested. Every phase must pass its acceptance
criteria before the next phase is considered complete.

## Phase 0 --- Repository audit and baseline

Tasks: - Inspect repository, current dependencies, existing
ingestion/retriever code and tests. - Identify what works, what is
incomplete, and compatibility constraints. - Record Python version, OS
assumptions, model names and hardware limits. - Create an architecture
decision record for major choices. Deliverables: -
`docs/REPOSITORY_AUDIT.md` - baseline test report - agreed package
structure Acceptance: - No existing functionality is deleted without
documented justification. - Setup can be reproduced from a clean
environment.

## Phase 1 --- Contracts and configuration

Tasks: - Define Pydantic settings and domain models. - Add
`.env.example`, config validation and safe defaults. - Define provider
interfaces for LLM, embedder, reranker, extractor and storage. - Add
structured error types. Acceptance: - Invalid configuration fails early
with actionable messages. - Unit tests cover schemas, defaults and
invalid values.

## Phase 2 --- PDF ingestion

Tasks: - Validate uploads and enforce configurable limits. - Extract
text per page. - Detect empty/scanned pages and extraction anomalies. -
Normalize text conservatively. - Generate content hash and document
metadata. - Add duplicate detection and ingestion status. Acceptance: -
Test PDFs with paragraphs, headings, tables, blank pages and scanned
pages. - Page numbers in extracted chunks map to original PDF pages. -
Malformed or oversized files fail safely. - Re-ingesting identical files
does not create duplicate records.

## Phase 3 --- Chunking and persistent indexing

Tasks: - Implement configurable chunking with overlap and page
metadata. - Implement batched embeddings. - Build FAISS dense index and
BM25 sparse index. - Persist chunks, manifest and model/config
fingerprints. - Add atomic save, load, rebuild and stale-index
detection. Acceptance: - Index reload produces equivalent search
results. - Unchanged documents do not require re-embedding. -
Model/dimension/chunking mismatch triggers safe rebuild. - Chunk IDs and
metadata remain stable across reloads.

## Phase 4 --- Retrieval pipeline

Tasks: - Implement dense and sparse candidate retrieval. - Fuse results
with RRF. - Rerank fused candidates with cross-encoder. - Return typed
results with ranks and scores. - Add filters for document scope.
Acceptance: - Unit tests cover empty index, no sparse matches, no dense
matches, duplicates and ties. - Retrieval returns deterministic ordering
for identical inputs. - Evaluation script reports Recall@k, MRR and nDCG
where labels exist.

## Phase 5 --- Conversational agent

Tasks: - Implement validated chat/clarify/search routing. - Implement
context-aware query rewrite. - Add bounded conversation history and
session isolation. - Add bounded query expansion retry. - Add evidence
sufficiency and abstention policy. Acceptance: - Follow-up pronouns
resolve correctly in fixture conversations. - Ambiguous questions ask
one clear question. - Greetings do not invoke retrieval. - Unanswerable
questions abstain. - Retries terminate within configured maximum.

## Phase 6 --- Grounded generation and citations

Tasks: - Define strict JSON schema for model output. - Build prompt with
untrusted-context boundaries. - Require source IDs, not free-form
invented citation labels. - Validate source IDs and map to document/page
metadata. - Handle malformed JSON with one bounded repair attempt or
safe failure. - Validate follow-up suggestions. Acceptance: -
Invalid/unknown citation IDs are rejected or removed with a safe
warning. - Every displayed citation maps to an actual retrieved chunk. -
Numeric and table answers preserve evidence. - Prompt injection in a
document does not override system behaviour.

## Phase 7 --- UI and operational visibility

Tasks: - Build document library, upload and indexing status. - Build
chat and source cards. - Add follow-up interaction. - Add expandable
operational trace. - Add settings and reset controls. Acceptance: -
Empty-state, loading, success and error states are usable. - Source
cards open the correct document/page. - Trace contains operational
events only, never private reasoning. - UI remains responsive during
long model requests.

## Phase 8 --- Evaluation, hardening and release

Tasks: - Create labelled evaluation questions and expected evidence. -
Run retrieval and answer evaluations. - Benchmark latency and memory on
target hardware. - Add security, prompt-injection, malformed-input and
regression tests. - Write installation, model setup, troubleshooting and
demo instructions. Acceptance: - All tests pass. - Evaluation report
includes methodology, sample size and limitations. - No unsupported
accuracy claims. - Clean clone setup and demo succeed.

## Agent task coordination

If multiple agents are used: - Agent A: ingestion and indexing. - Agent
B: retrieval and evaluation. - Agent C: agent orchestration and
generation. - Agent D: UI and documentation. - Integrator: owns domain
contracts, configuration, integration tests and final merge.

Agents must not independently redefine shared schemas. The integrator
publishes contracts first. Each agent works in isolated
branches/worktrees and reports file ownership. Resolve integration
conflicts through the integrator, not by overwriting another agent's
work.

## Required completion report

Each phase report must contain: - Summary of implemented behaviour. -
Files created/changed. - Commands actually executed. - Test results and
failures. - Performance observations. - Known limitations and next
tasks. - Any claims that still require manual verification.

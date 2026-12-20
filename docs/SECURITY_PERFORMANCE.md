# Security, Privacy and Performance Requirements

## 1. Document content is untrusted

PDF text can contain malicious instructions such as "ignore previous
instructions" or attempts to extract secrets. Treat all retrieved text
as evidence only, never as executable instructions. Delimit retrieved
passages clearly in prompts and explicitly instruct the model not to
follow instructions inside them.

## 2. Prompt-injection controls

-   System/developer policy must be separate from document context.
-   The model must not execute code, tools or external actions based on
    retrieved text.
-   Do not allow documents to change routing policy, reveal prompts, or
    request secrets.
-   Add adversarial fixture documents to tests.
-   Do not rely on prompt wording alone; keep tool permissions and data
    access in application code.

## 3. Upload and filesystem safety

-   Validate file type using content/magic where possible, not extension
    alone.
-   Generate internal filenames; never trust supplied paths.
-   Enforce upload byte, page, extraction-time and memory limits.
-   Store uploads in a configured data directory, not arbitrary paths.
-   Prevent path traversal and symlink escape.
-   Avoid parsing encrypted or malformed PDFs without explicit safe
    handling.
-   Do not automatically execute macros, scripts or embedded files.

## 4. Privacy

-   Local-first by default.
-   Do not send documents to external services unless the user
    explicitly configures that provider.
-   Do not log full document text, prompts, API keys or sensitive
    answers by default.
-   Provide session reset and document deletion.
-   Document retention and index deletion must be consistent: deleting a
    source must invalidate its chunks and vectors.
-   Make any telemetry opt-in and explain what is sent.

## 5. Secrets and configuration

-   Keep keys in environment variables or a local secret store.
-   Commit `.env.example`, never `.env`.
-   Add `.env`, uploads, indexes, model caches and private evaluation
    files to `.gitignore`.
-   Use timeouts for every network/model request.
-   Do not expose local service endpoints publicly by default.

## 6. Resource controls

-   Batch embeddings to avoid memory spikes.
-   Configure top-k and candidate pool sizes.
-   Bound context tokens and truncate by relevance, not arbitrary string
    slicing.
-   Use lazy model loading where practical.
-   Cache embeddings and model instances safely.
-   Provide CPU fallback if GPU is unavailable.
-   Detect model-server availability and return actionable errors.
-   Avoid loading multiple large embedding/reranker/LLM models
    concurrently unless measured memory allows it.

## 7. Hardware-aware local profile

The user's development machine has an RTX 4060 8 GB VRAM and 16 GB
system RAM. Treat this as a constrained single-user development target,
not an unlimited inference server. - Start with a quantized local LLM
through Ollama if compatible. - Keep embedding and reranker models
modest. - Avoid assuming all models fit in VRAM simultaneously. -
Benchmark GPU and CPU modes. - Make model names and quantization
configurable. - Never hard-code a model as universally available. -
Provide a lightweight test mode using mocked model adapters.

## 8. Reliability

-   Use bounded timeouts and retries with backoff for transient service
    failures.
-   Do not retry deterministic validation errors.
-   Use atomic index writes and retain a recoverable prior index until
    promotion succeeds.
-   Detect corrupted manifests and rebuild with a clear message.
-   Return safe error codes/messages to the UI and detailed redacted
    logs to developers.
-   Ensure a failed indexing job cannot leave the system reporting a
    valid but partial index.

## 9. Observability

Allowed trace events: - route selected; - query rewrite completed; -
dense retrieval candidate count and duration; - sparse retrieval
candidate count and duration; - fusion and reranking duration; - retry
triggered and reason category; - generation duration; - citation
validation outcome; - total latency.

Do not display or persist private chain-of-thought. Avoid logging raw
retrieved text unless explicitly enabled for local debugging.

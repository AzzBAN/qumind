# RAG, Model & Prompt Rules

## Local models only

- Every model runs on self-hosted, OpenAI-compatible inference servers (vLLM in production, Ollama in development). No hosted LLM or embedding API, and no SDK for one, is ever added as a dependency.
- Call models only through `core/llm` using a **role**: `generator`, `verifier`, `topic_extractor`, `embedder`, `reranker`. Model names and URLs come from config.
- The final models aren't chosen yet. Code must work with any OpenAI-compatible model; never depend on one model's quirks or special tokens.

## Structured output

1. Request JSON-schema-constrained decoding when the server supports it.
2. Always parse with Pydantic (`model_validate_json`).
3. On failure: up to 2 repair retries with the validation error in the prompt, then fail the step with a typed error.
4. Never `eval`, never regex-extract JSON from free text as the primary path.

## Prompts

- Prompts are files under `pipelines/<name>/prompts/` (or `core/topics/prompts/`), with a version in the filename or front-matter (e.g. `generate.v3.md.j2`).
- Changing a prompt means bumping its version and running the eval smoke suite. Record the prompt version in job output metadata.
- No product vocabulary in core prompts.
- Source content goes in delimited blocks with IDs, so the model can cite `source_chunk_ids`.

## Indexing

- Chunking is structure-aware (headings → paragraphs), 300–800 tokens, small overlap. Every chunk keeps its document `path`.
- Every vector row stores `embedding_model`. Never mix embedding models in one similarity query; filter by the active model.
- Re-indexing is idempotent and keyed by `content_hash`. Already indexed, unchanged content is never re-embedded (a `failed` document is re-queued, spec D16).
- Topic merge uses embedding similarity within a collection. Merged topics get an alias (`old_id → new_id`); topic IDs returned to clients are always canonical.

## Retrieval

- Strategies live in `core/retrieval`: `full_scope`, `coverage`, `targeted`, `similarity`. A pipeline picks one; it doesn't reimplement retrieval.
- `coverage` must guarantee that every top-level path group gets representation (minimum share) and must rotate topics via `recent_topic_ids`.
- Always respect a token budget; never send unbounded context.
- Filtering by namespace and collection allow-list happens before ranking (see isolation rules).

## Built-in checks

Checks run in this order and drop failing items. They never "fix" them silently:
1. **Schema**: each item is validated alone against the client's schema.
2. **Citation**: `cited_source_ids` is non-empty and a subset of the task's chunks; `topic_ids` and `document_keys` are derived from the database.
3. **Grounding verification**: the `verifier` sees only the cited chunks and the item; anything not `supported` is dropped. Inline by default; an explicit opt-out marks items `unverified`.

Failing items are reported with a reason code, never returned. Qumind does not judge a batch (no shortfall rule, no ambiguity or dedup gate); those belong to the client. Prefer a different model for `verifier` than for `generator`.

## Metering

Every model call records a `usage_event`: role, model, input/output tokens, `duration_ms`, estimated `cost_micros` (integer, from a configured internal rate). No call bypasses metering, with one exception: the worker-startup embedding dimension probe has no namespace to meter against, so it uses a log-only recorder (structured log, no `usage_event` row; spec §9.8).

## Capacity

Concurrency per model role is capped in config. Never fan out unbounded parallel model calls; use a semaphore.

## Evals

- `evals/` holds synthetic or cleared golden sets, covering every language client content uses (**Indonesian is the first required language**).
- Metrics: verifier precision and recall on seeded supported, unsupported, and insufficient fixtures, citation validity rate, coverage evenness, similarity score sanity, latency, and tokens per job. Question-quality metrics are the client's.
- Any change to prompts, models, chunking, topic merge, or retrieval must pass the smoke suite; report the before/after numbers in the PR.

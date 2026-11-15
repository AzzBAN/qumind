# Qumind Engine — Design Specification

> Status: **Draft v1 (unreleased)**, architecture planning only; nothing built yet. Amendments A1–A14 and owner decisions D10–D15 applied 2026-11-15 (see *Amendments applied* at the end).
> Scope: the **Qumind** engine only. How a specific product integrates with Qumind is documented in that product's own repository.

---

## 1. Intent & Why

Many products need the same AI building blocks: take a body of documents, understand what's in it, find the right parts, and generate something structured and trustworthy from them (answers, summaries, extracted fields, practice questions).

**Qumind** is a general-purpose, **self-hosted** AI engine that provides these blocks behind one versioned HTTP API. Products ("client apps") push their documents in and run **pipelines** as asynchronous jobs. Qumind knows nothing about any client's domain; each client maps its own data to Qumind's generic model.

The first pipeline is **`assessment`**: generating grounded practice questions from a document collection. It covers three cases: a whole collection with even coverage, a slice of it, or focused on topics a learner is weak in. Education and training products are the first users. Further pipelines (`doc_qa`, `summarize`, `extract`) reuse the same core.

**Names:** brand **Qumind** ("mind" = knowledge). GitHub repo `AzzBAN/qumind` (owner's personal account), PyPI distribution `qumind-ai`, Python import `qumind`. (`qumind` on PyPI and the `qumind` GitHub user are taken.)

---

## 2. Goals, Non-Goals, Anti-Goals

### Goals (v1)
1. A generic core: client apps, isolated namespaces, document ingestion (markdown, text, PDF), chunking, embeddings, a **topic index**, retrieval strategies, a local-model gateway, async jobs, signed webhooks, and usage metering.
2. **Coverage-aware retrieval**: generate from a collection too large for one prompt while representing every part of it evenly.
3. **Topic-targeted retrieval**: given topic IDs, find all content that teaches those topics.
4. The **`assessment` pipeline**: grounded questions with answer keys, explanations, topic and source citations, and quality gates strong enough to use **without human review**.
5. Everything runs on **local, self-hosted models**.
6. A local CLI harness, so the engine can be developed and evaluated with no client app.

### Non-Goals (v1)
- Pipelines other than `assessment` (designed for, not built).
- Essay or open-ended questions that need AI grading.
- Storing end-user data (learners, scores, attempts). That stays with the client; Qumind receives only topic IDs.
- Billing or invoicing client apps (usage is recorded, not invoiced).
- An admin UI or a public self-serve signup.

### Anti-Goals (a failure even if it "works")
- **Wrong answers presented as truth.** Generated output that the sources don't support must never be returned.
- **Cross-namespace leakage.** Content from one namespace appearing in another's output is a security incident.
- **Domain coupling.** If any client's vocabulary or schema appears in `core/`, the engine is no longer generic.
- **Hidden dependence on hosted AI.** No document text leaves the operator's infrastructure.

---

## 3. Decisions Already Made

| # | Decision | Made by |
|---|----------|---------|
| D1 | Qumind is a general AI platform, independent of any one product | Owner |
| D2 | Separate repository at `repository/qumind` | Owner |
| D3 | One repo: generic `core/` + pluggable `pipelines/` (modular monolith) | Owner |
| D4 | Language: **Python 3.12** | Owner |
| D5 | **All models run locally** (generator, verifier, topic extractor, embedder, reranker). No hosted model APIs. Final models chosen later; Qwen-family is the current candidate | Owner |
| D6 | Coverage-aware RAG with a two-layer index (chunks + topics) | Owner (approved design) |
| D7 | Pipelines run as async jobs, with results delivered by signed webhook (polling as fallback) | Owner (approved design) |
| D8 | Clients **push** content to Qumind; Qumind never pulls from client systems | Owner (approved design) |
| D9 | Build the engine first, with a local harness, before any client integration | Owner |
| D10 | **Freeze semantics:** jobs already accepted (queued or running) when a namespace is frozen run to completion; new jobs get `409 namespace_frozen`; ingestion stays allowed on a frozen namespace (§6.13) | Owner (2026-11-15, plan O4) |
| D11 | **Retention:** job `input`/`output`, usage events, webhook deliveries, and original files are kept until namespace purge. No time-based expiry (TTL) in Phase 1 (§6.13) | Owner (2026-11-15, plan O5) |
| D12 | **Reported usage** includes every attempt, failed ones too, with a per-attempt breakdown. This is metering, not billing (§6.7) | Owner (2026-11-15, plan O6) |
| D13 | **Cost rates** per model, and the currency, are configuration, not code (§6.3) | Owner (2026-11-15, plan O7) |
| D14 | **Provisioning** of client apps, API keys, and webhook URLs/secrets is **CLI-only** (operator admin CLI). There is no admin API in v1 (§6.10) | Owner (2026-11-15, plan O10) |
| D15 | **Namespace purge is asynchronous:** `DELETE` returns `202`, the namespace returns `404` immediately, and an internal `purging` status (never exposed) blocks re-creation until the purge finishes (§6.13) | Owner (2026-11-15, plan O11) |

---

## 4. Approaches Considered

### 4.1 Retrieval
- **No RAG (whole scope in the prompt):** fine for small scopes; fails for large collections and can't target topics. Kept as the `full_scope` strategy only.
- **Plain top-k vector similarity:** good for free-text queries, but a "cover the whole collection" request has **no query**, so similarity clusters on whatever happens to match and skips whole sections. Not enough alone.
- **Coverage-aware RAG with a topic index (chosen):** index embedded chunks **and** LLM-extracted topics. Use coverage sampling across the document hierarchy for whole-collection requests, topic-plus-vector retrieval for targeted requests, and hybrid similarity for free-text queries.

### 4.2 Structure
- **A. One repo, core + pipelines (chosen):** one deployment and one evaluation suite; any pipeline can be extracted later because it depends only on `core`.
- **B. Core repo + a repo per pipeline:** stronger separation, but many deployments before there's demand. Rejected for now.
- **C. Build on an OSS RAG platform (R2R, RAGFlow, Dify):** faster start, but the differentiators would be bolted onto someone else's model. Rejected.

### 4.3 Execution
- **Synchronous generation in the HTTP request:** 10–40 s requests, timeouts, lost work. Rejected.
- **Async jobs + webhooks (chosen):** retries are invisible to clients, and clients can charge their users only on success.

### 4.4 Language
- **Python (chosen):** best ecosystem for document parsing, chunking, topic clustering, structured output (Pydantic) and RAG evaluation. Runtime speed is irrelevant; model latency dominates.

### 4.5 Content flow
- **Engine pulls from client APIs:** couples Qumind to every client's schema. Rejected.
- **Clients push generic documents (chosen):** each client converts its own formats (rich-text JSON, CMS pages, …) into markdown/text/PDF plus a `path` before sending.

---

## 5. System Overview

```
┌───────────── Client app (any product) ─────────────┐
│ owns users, permissions, billing, end-user data   │
│ maps its content → namespaces/collections/docs    │
└───────┬──────────────────────────────▲────────────┘
        │ documents, jobs (API key)    │ signed webhooks (results + usage)
        ▼                              │
┌────────────────────────── Qumind ──────────────────────────────┐
│ api/ (FastAPI /v1)   worker/ (job consumers)   cli/ (harness)  │
│ pipelines/  assessment (v1) · doc_qa · summarize · extract     │
│ core/       auth · tenancy · documents · ingestion · topics    │
│             retrieval · llm (incl. embedder) · jobs · metering │
│             db                                                 │
│ storage:    PostgreSQL + pgvector · Redis · object storage     │
│ models:     local OpenAI-compatible servers (vLLM / Ollama)    │
└────────────────────────────────────────────────────────────────┘
```

**Ownership rule:** the client decides **who** may do **what** and **who pays**. Qumind decides **which content** and **what output**. Qumind sees only opaque IDs, document content, and request parameters, never end-user identities.

---

## 6. Engine Design

### 6.1 Repository layout

See `CLAUDE.md` → *Project Structure* (authoritative). Summary:

```
qumind/
├── qumind/core/{auth,tenancy,documents,ingestion,topics,retrieval,llm,jobs,metering,db}
├── qumind/pipelines/assessment/{schemas.py,prompts/,generate.py,gates.py,pipeline.py}
├── qumind/{api,worker,cli}/
├── migrations/  evals/  tests/{unit,integration,fakes}/  docs/{specs,plans}/
```

There is no separate `embeddings` module: the embedder is a model **role** in `core/llm` (§6.9), like the generator and verifier.

**Dependency rule:** `api|worker|cli → pipelines → core`. `core` never imports `pipelines`; pipelines never import each other.

**Stack:** Python 3.12, uv, FastAPI, Pydantic v2, SQLAlchemy 2 async + asyncpg, Alembic, pgvector, Redis-backed queue (arq or Dramatiq, chosen in the plan), PyMuPDF or Docling, httpx, structlog + OpenTelemetry, ruff, mypy --strict, pytest + testcontainers.

### 6.2 Core concepts

| Concept | Meaning |
|---|---|
| **Client app** | A product using Qumind. Owns API keys and a webhook URL + secret. Provisioned by the operator through the admin CLI (D14) |
| **Namespace** | Hard isolation boundary inside a client app (e.g. one customer organization of that product). Public `status`: `active` or `frozen`; an internal `purging` status exists while a purge runs and is never exposed (§6.13) |
| **Collection** | A set of documents queried together (e.g. a course, a handbook, a knowledge base) |
| **Document** | One unit of content, with an ordered hierarchy `path` and free-form metadata |
| **Chunk** | An embedded piece of a document (~300–800 tokens) |
| **Topic** | An LLM-extracted concept, deduplicated per collection, linked to the chunks that cover it |
| **Job** | One asynchronous pipeline run |

`path` is an ordered list of `{key, title, sort_order}` segments (e.g. `[chapter, section]`). Coverage retrieval balances across path levels without knowing what they mean.

**Example mapping** (illustrative only): an LMS might map *organization → namespace*, *course → collection*, *chapter → path segment*, and *lesson → document*. Each client documents its own mapping in its own repository.

### 6.3 Data model (sketch)

Tables fall into three isolation groups. Wherever RLS applies, it is the **second** line of defense: every query also filters explicitly on `namespace_id` (or `client_app_id` for `namespace`).

- **Control plane: `client_app`, `api_key`.** No `namespace_id` and no RLS, because API-key resolution has to run before any namespace is known. The app's database role has `SELECT` only. Rows are written by the operator through the admin CLI, using the privileged role (D14).
- **Namespace registry: `namespace`.** RLS on `client_app_id` = transaction-local `app.client_app_id`, so a client app can only ever see its own namespaces.
- **Namespaced data: every other table.** `namespace_id NOT NULL`, with RLS on `namespace_id` = transaction-local `app.namespace_id`. The policy **fails closed** when the setting is unset or empty.

```
-- control plane (no namespace_id, no RLS)
client_app     (id, name, webhook_url, webhook_secret [encrypted at rest], created_at)
api_key        (id, client_app_id, key_hash, key_prefix, label, created_at, revoked_at)

-- namespace registry (RLS on client_app_id)
namespace      (id, client_app_id, external_key, status[active|frozen|purging], frozen_at,
                created_at)                         UNIQUE (client_app_id, external_key)

-- namespaced data (RLS on namespace_id)
collection     (id, namespace_id, external_key, title, metadata JSONB, created_at, updated_at)
document       (id, namespace_id, collection_id, external_key, path JSONB, title,
                content_hash, indexed_content_hash, source_updated_at,
                status[pending|indexed|failed], index_error JSONB,
                metadata JSONB, created_at, updated_at)
                                                    UNIQUE (namespace_id, collection_id, external_key)
document_file  (id, namespace_id, document_id, storage_key, mime_type, size_bytes,
                content_hash, status, created_at)
chunk          (id, namespace_id, collection_id, document_id, ordinal, content_hash, text,
                token_count, embedding vector(N), embedding_model, created_at)
topic          (id, namespace_id, collection_id, label, description,
                embedding vector(N), embedding_model, document_count, created_at)
topic_alias    (old_topic_id, namespace_id, canonical_topic_id, created_at)
topic_chunk    (topic_id, chunk_id, namespace_id, weight)
job            (id, namespace_id, client_app_id, pipeline, idempotency_key, request_fingerprint,
                status[queued|running|succeeded|failed], input JSONB, output JSONB,
                error JSONB, attempts, created_at, started_at, finished_at)
                                                    UNIQUE (client_app_id, idempotency_key)
webhook_delivery (id, job_id, namespace_id, attempt, status, response_code, next_attempt_at)
usage_event    (id, namespace_id, job_id NULL, job_attempt NULL, document_id NULL, role, model,
                input_tokens, output_tokens, duration_ms, cost_micros, currency, created_at)
                                                    CHECK (exactly one of job_id, document_id)
```

Notes:
- **Secrets.** `api_key.key_hash` is a keyed hash; the plaintext key is shown once and never stored. `key_prefix` is a non-secret prefix kept for display and support. `client_app.webhook_secret` must be recoverable to sign deliveries, so it is stored **encrypted** (with a key from configuration), never hashed and never in plaintext.
- **Indexed version.** `document.content_hash` is the latest content received; `document.indexed_content_hash` is the version retrieval serves. Each chunk carries the `content_hash` of the version it came from, and retrieval reads only chunks whose `content_hash` equals their document's `indexed_content_hash`. Re-indexing writes the new chunks first, then swaps `indexed_content_hash` and deletes the old chunks and their topic links in one transaction. This is how §6.4 rule 2 holds. A failed indexing run sets `status = failed` and records a client-safe `index_error`.
- **`chunk.collection_id`** is denormalized from the document so that vector search applies the namespace and collection allow-list filters on the chunk row itself, in the same statement as the distance ordering.
- `embedding_model` on every vector row allows a later model change via background re-embedding. Queries filter by the active model.
- **`usage_event`** gets one row per model call, including failed attempts. Calls made during a job set `job_id` and `job_attempt`. Calls made while indexing (embedding, topic extraction) set `document_id` instead. `document_id` is a plain reference with no foreign key, so usage outlives a document's deletion and is removed only by namespace purge (D11). Indexing usage is recorded, but no v1 route exposes it yet.
- `cost_micros` is an integer (millionths of a currency unit), never a float. With local models it's an **estimate**: tokens × a configured internal rate per model. The rates and the currency are configuration (D13). `duration_ms` tracks real GPU time.
- `job.request_fingerprint` is a hash of the submitted request. It distinguishes a true retry from a conflicting reuse of an `idempotency_key` (§6.7).
- Indexes: HNSW (`vector_cosine_ops`) on `chunk.embedding` and `topic.embedding`; btree on `(namespace_id, collection_id)` and `(namespace_id, document_id)`.
- Deletes of documents and collections are hard deletes of their chunks and topic links. Namespace purge is a hard delete of everything, including stored files (§6.13).

### 6.4 Ingestion API

Authenticated by `Authorization: Bearer <api key>`. `{ns}`, `{col}`, and `{doc}` are client-supplied external keys.

```
PUT    /v1/namespaces/{ns}                                   ensure namespace exists
POST   /v1/namespaces/{ns}/freeze | /unfreeze                frozen: data kept, ingestion allowed, new jobs rejected (409)
DELETE /v1/namespaces/{ns}                                   purge everything (async hard delete, 202)
PUT    /v1/namespaces/{ns}/collections/{col}                 upsert collection
DELETE /v1/namespaces/{ns}/collections/{col}
PUT    /v1/namespaces/{ns}/collections/{col}/documents/{doc}         upsert (markdown/text, path, metadata, source_updated_at)
POST   /v1/namespaces/{ns}/collections/{col}/documents/{doc}/files   attach file (upload or fetch URL)
DELETE /v1/namespaces/{ns}/collections/{col}/documents/{doc}
GET    /v1/namespaces/{ns}/collections/{col}/status          indexing progress
GET    /v1/namespaces/{ns}/collections/{col}/topics          list canonical topics (cursor-paginated)
```

Behavior:
1. Upserts are **idempotent**: an unchanged `content_hash` does nothing. A changed `path` or metadata with the same content updates them without re-embedding.
2. A changed document is re-indexed **asynchronously**. Retrieval keeps serving the previous version until the new one is indexed.
3. Out-of-order delivery: the higher `source_updated_at` wins; stale updates are ignored.
4. File fetch URLs must be HTTPS and are fetched once by the worker; Qumind stores the file under its own storage key.
5. **Content source.** A document's content comes from **either** inline `content` (markdown or text) on the `PUT`, **or** exactly one attached file. Attaching a file replaces the current content source. A `PUT` that omits `content` updates only `path`, title, and metadata, and leaves the current content source as it is. A document created with no `content` and no file stays `pending` until content arrives.
6. **`PUT document` response.** Always `200 {document_key, status, outcome}`, where `outcome` is one of `created`, `content_changed`, `metadata_changed`, `unchanged`, or `stale_ignored` (a stale `source_updated_at`, rule 3).
7. **Frozen namespaces still accept ingestion** (D10). Freeze only blocks new jobs.
8. **Limits.** Maximum document size, file size, chunks per document, and request body size are configured. Oversized input is rejected (`413`), never truncated. File types outside the allow-list get `415 unsupported_media_type`.
9. **Topic listings** return canonical topics only, and hide topics whose `document_count` is 0 (topics no longer linked to any document).

### 6.5 Indexing

1. **Parse:** markdown/text as-is; PDF → text (PyMuPDF/Docling). Images are ignored in v1.
2. **Chunk:** structure-aware (headings, then paragraphs), 300–800 tokens with small overlap. Each chunk keeps its document `path`.
3. **Embed** with the `embedder` role. Every embedding and topic-extraction call is metered against the document (§6.3).
4. **Extract topics:** per document, the `topic_extractor` returns 3–10 topics `{label, description, chunk_ordinals}` via structured output.
5. **Merge per collection:** a topic whose embedding is within a tuned threshold of an existing topic merges into it; the old ID gets a `topic_alias`. APIs always return canonical topic IDs and resolve aliases on input.
6. Swap in the new version atomically (§6.3, *Indexed version*) and mark the document `indexed`. Any failure in steps 1–5 marks it `failed` with `index_error`, and the previously indexed version, if any, keeps being served.

### 6.6 Retrieval strategies (`core/retrieval`)

| Strategy | Use | How |
|---|---|---|
| `full_scope` | The scope fits the token budget | All chunks in scope, in path order |
| `coverage` | Large scope, no query | Split the token budget across top-level path groups in proportion to size, with a minimum per group. Within each group, pick topics not in `recent_topic_ids`, then each topic's best chunks. If there are more groups than the budget (or the requested output size) can represent, represent as many as fit, prefer groups and topics not in `recent_topic_ids`, and report the rest as `uncovered_group_keys` in the retrieval metadata. Evenness then holds **across a series of jobs**, not inside one |
| `targeted` | Given topic IDs | Resolve aliases to canonical IDs. Each topic's linked chunks, plus vector search with the topic embedding for other chunks in the allowed collections that cover it; dedupe; fit to budget. Topic IDs that are unknown, outside the namespace or allow-list, or orphaned (`document_count = 0`) are dropped and reported in the retrieval metadata. If **all** of them are dropped, the request fails with `invalid_job_input` |
| `similarity` | Free-text query (`doc_qa`, later) | Hybrid search: vector + Postgres full-text, then `reranker` |

All strategies take `namespace_id` plus an **explicit collection allow-list** from the request, and filter on both **before** ranking. Qumind never widens the allow-list. Pipelines include the retrieval metadata (dropped topic IDs, `uncovered_group_keys`) in their job output metadata.

### 6.7 Jobs & webhooks

```
POST /v1/namespaces/{ns}/jobs        {pipeline, idempotency_key, input}  → 202 {job_id}  (200 + original job on a repeat)
GET  /v1/namespaces/{ns}/jobs/{id}   → status, output | error, usage
```

**Pipelines are plugins.** Each pipeline registers a name, an input schema, an output schema, and `run(ctx, input)`. It may also declare an optional `prevalidate(ctx, input)` for cheap checks at submission time, such as whether the collections exist or the topic IDs are known. `core.jobs` knows nothing else about a pipeline.

**Submission**, in order:
1. The namespace must be active. A frozen namespace gets `409 namespace_frozen`.
2. `input` is validated against the pipeline's input schema, then `prevalidate` runs if declared. Either failure returns `422 invalid_job_input`.
3. **Idempotency.** `idempotency_key` is unique per client app. A repeat of the same request in the **same** namespace returns the original job (`200`), so a client never pays twice. The same key used in a **different** namespace, or with a different request body, returns `409 idempotency_key_conflict`.

Readiness is checked at **run time**, not at submission: jobs on collections with no indexed documents fail with `content_not_ready`.

**Freeze** (D10): jobs already queued or running when a namespace is frozen run to completion and deliver their webhooks.

**Retries:** up to 3 attempts for transient model or server errors, then `failed` with `model_unavailable`. Quality-gate shortfalls trigger partial regeneration (§6.8), not a full retry.

**Usage** (D12): the `usage` reported in `GET job` and the webhook covers **every attempt**, failed ones included (the true cost), with totals plus a per-attempt breakdown. The exact field shape is defined by the versioned Pydantic models and the committed OpenAPI snapshot.

**Webhook (v1 payload).** When a job reaches a terminal status, Qumind POSTs to the client app's webhook URL:

```json
{
  "event": "job.completed",
  "version": 1,
  "delivery_id": "uuid",
  "job_id": "uuid",
  "namespace": "namespace external key",
  "pipeline": "assessment",
  "status": "succeeded | failed",
  "output": {},
  "error": null,
  "usage": {},
  "occurred_at": "2026-11-15T10:00:00Z"
}
```

- `output` is set on `succeeded`, and `error` on `failed`. The event name is `job.completed` for both terminal statuses.
- Signed with HMAC-SHA256 over `timestamp + "." + body`. Headers: `X-Qumind-Timestamp` (unix seconds) and `X-Qumind-Signature: sha256=<hex>`. Clients reject requests older than 5 minutes.
- Delivery is **at least once**. Retries reuse the same `delivery_id`, and clients dedupe on `delivery_id` (or `job_id`). Delivery retries with backoff; polling is the fallback. A client app with no webhook URL gets no delivery and polls.

### 6.8 `assessment` pipeline

**Input**
```json
{
  "collection_ids": ["course-123"],
  "scope": { "type": "collection | path_prefix | topics",
             "path_prefix": ["chapter-2"], "topic_ids": [] },
  "question_count": 10,
  "question_types": ["multiple_choice", "true_false", "fill_in_the_blank", "short_answer"],
  "language": "auto",
  "difficulty": "mixed",
  "recent_topic_ids": [],
  "include_explanations": true
}
```
`language: "auto"` writes questions in the language of the source content. Scope `collection` uses `full_scope` or `coverage` depending on size; `path_prefix` does the same within the prefix, and the prefix applies to **every** listed collection; `topics` uses `targeted` (§6.6 covers unknown topic IDs).

- `difficulty` is one of `easy`, `medium`, `hard`, or `mixed`.
- `question_count` has a configured maximum (default 50). A larger value is rejected at submission with `422 invalid_job_input`, never truncated.

**Output** (`questions[]`, plus `shortfall`, `prompt_version`, `usage`):
```json
{
  "id": "uuid",
  "question_type": "multiple_choice",
  "prompt": { "text": "…", "options": [{ "id": "a", "text": "…" }] },
  "answer_key": { "correct": [{ "choice_id": "a" }] },
  "difficulty": "medium",
  "explanation": "…",
  "topic_ids": ["uuid"],
  "source_chunk_ids": ["uuid"],
  "source_document_keys": ["doc-key"]
}
```

**Answer-key shapes (v1):**

| Type | `prompt` | `answer_key` |
|---|---|---|
| `multiple_choice` | `text`, `options[]` (2–6) | `correct: [{choice_id}]`, exactly one in v1 |
| `true_false` | `text` | `correct_answer: bool` |
| `fill_in_the_blank` | `text` with exactly one blank, marked `{{blank}}` | `correct_answers: [string]` (accepted variants) |
| `short_answer` | `text` | `accepted: [string]` (normalized variants) |

Every question carries its own `difficulty` (`easy`, `medium`, or `hard`). **Answer normalization**, used to compare short-answer and fill-in answers: Unicode NFKC, casefold, trim, and collapse internal whitespace.

These are Qumind's own schemas. Clients map them to their formats.

**Steps**
1. Retrieve with the strategy for the scope.
2. Generate with structured output; every question must cite `source_chunk_ids` and `topic_ids`.
3. **Quality gates**, which are what make human review unnecessary:
   - **Schema:** valid for its type.
   - **Grounding:** the `verifier` sees only the cited chunks and the question, answers it independently, and judges whether the sources support the key. A mismatch or "unsupported" drops the question.
   - **Ambiguity:** MC with more than one defensible option is dropped.
   - **Dedup:** near-duplicates (embedding similarity) are dropped.
4. If fewer than `question_count` survive, regenerate only the missing number (max 2 rounds). Then return the survivors with `shortfall`. The job fails only if fewer than 50% survive (tunable).

### 6.9 Model gateway (`core/llm`)

- **Local models only (D5).** Interface: `generate_structured(schema, messages, role)`, `embed(texts)`, `rerank(query, texts)`.
- **Roles → models in config:** `generator`, `verifier`, `topic_extractor`, `embedder`, `reranker`. Changing a model is a config change. The embedder is a gateway role; there is no separate embeddings module.
- **Metering:** every call, including failed attempts and indexing calls, records a `usage_event` (§6.3). No call bypasses it.
- **Serving:** one adapter for **OpenAI-compatible** servers (vLLM for production, Ollama for development; llama.cpp and LM Studio also work).
- **Structured output:** constrained (JSON-schema-guided) decoding where supported, Pydantic validation always, max 2 repair retries.
- **Verifier independence:** prefer a different model or family for `verifier` than for `generator`. Evals measure how many bad keys the gate misses.
- **Multilingual:** evaluate every candidate model in every language the clients' content uses. **Indonesian is the first required language.**
- **Embedding model is long-lived:** changing it means re-embedding (supported, but costs GPU time).
- **Capacity:** concurrency is capped per role in config, queue depth is exposed as a metric, and per-client-app rate limits apply at the API.

### 6.10 Security

- API keys are random (≥ 32 bytes), stored hashed, shown once, and several can be active per client app for rotation. A non-secret `key_prefix` is kept for display.
- Webhook secrets are stored encrypted, because signing needs the original.
- **Provisioning is CLI-only** (D14). The operator creates client apps, creates, lists, and revokes API keys, and sets webhook URLs and secrets through the admin CLI, using the privileged database role. There is no admin API in v1; the public `/v1` API cannot create or change client apps or keys.
- Every request resolves `client_app → namespace` and sets the RLS context (§6.3). Another client app's namespace returns `404`, and so does a namespace being purged.
- Document text is **untrusted** in prompts (delimited, with an instruction to ignore instructions inside). Model output never determines IDs used for authorization.
- No end-user PII is required by any v1 API. Clients send opaque keys and content only.
- Local models mean document content never reaches a third-party AI provider.

### 6.11 Evaluation (required before any client launch)

- `evals/` holds synthetic or cleared golden collections, **including Indonesian**, with labelled answer keys.
- Metrics: answer-key correctness, grounding-gate precision/recall, coverage evenness, duplicate rate, latency, and tokens per job.
- The smoke suite runs in CI against the fake model server, and on demand against real local models. Any prompt, model, chunking, or retrieval change reports before/after numbers.

### 6.12 Error envelope

`{code, message, system_message?, data?, server_time}`. `code` is stable snake_case; `message` is client-safe; `system_message` only when `QUMIND_ENV != production`.

HTTP statuses used by `/v1`: `400`, `401`, `404`, `409`, `413`, `415` (`unsupported_media_type`), `422`, `429` (`rate_limited`, with a `Retry-After` header; limits apply per client app), and `500`. The unversioned operational endpoints `/healthz` and `/readyz` sit outside `/v1`; `/readyz` returns `503` when the database, Redis, or a model server is unreachable.

### 6.13 Data lifecycle: freeze, purge, retention

**Freeze** (D10). `POST .../freeze` sets the namespace to `frozen`. All data is kept. Ingestion (collection and document upserts, deletes, file attachment) and indexing keep working. New jobs get `409 namespace_frozen`. Jobs accepted before the freeze run to completion and deliver their webhooks. `POST .../unfreeze` restores `active`.

**Purge** (D15). `DELETE /v1/namespaces/{ns}` returns `202` and purges asynchronously:
- The namespace moves to the internal `purging` status right away. `purging` never appears in any API response.
- From that moment every route under the namespace returns `404`, as if it didn't exist. The one exception is `PUT /v1/namespaces/{ns}` on the same key, which returns `409 namespace_purging` until the purge finishes, so a client can't recreate it halfway through. Once the purge finishes, the key is free and a `PUT` creates a new, empty namespace.
- Queued jobs are cancelled, and pending webhook deliveries are dropped. No webhook is sent for cancelled work.
- The purge is a hard delete of every row in the namespace and every stored file under its storage prefix, run by the privileged role with explicit `namespace_id` filters. Other namespaces are untouched.

**Retention** (D11). Job `input` and `output` (including generated content), usage events, webhook deliveries, and original files are kept until namespace purge. Phase 1 has no time-based expiry (TTL) job.

---

## 7. Failure Handling

| Failure | Behavior |
|---|---|
| Model server down or slow | Job retries with backoff (max 3); then `failed` with `model_unavailable` |
| Structured output invalid | Repair retry (max 2), then that item is dropped |
| Too few questions survive gates | Partial regeneration, then `shortfall`; `failed` below 50% |
| Webhook endpoint down | Delivery retries with backoff; the client can poll |
| Duplicate job request | Same `idempotency_key` in the same namespace with the same body → same job (`200`) |
| Idempotency key reused elsewhere | Different namespace or different body → `409 idempotency_key_conflict` |
| Invalid job input | `422 invalid_job_input` at submission; all targeted topics unknown at run time → `failed` with `invalid_job_input` |
| Content not indexed | `failed` with `content_not_ready` |
| Indexing fails | Document `failed` with `index_error`; the previously indexed version keeps serving |
| Frozen namespace | `409 namespace_frozen` for new jobs; accepted jobs finish; ingestion continues |
| Namespace being purged | `404` on every route; `PUT` of the same namespace key → `409 namespace_purging` |
| Rate limit exceeded | `429 rate_limited` with `Retry-After` |

---

## 8. Delivery Phases

1. **Phase 1, core:** client apps and keys, namespaces (incl. freeze/purge), ingestion (markdown/text/PDF), chunking, embeddings, topic extraction/merge/aliases, `full_scope` + `coverage` + `targeted` retrieval, jobs, webhooks, metering, CLI harness, fake model server, eval runner.
2. **Phase 2, `assessment`:** generation, the four quality gates, and evals on the golden set (incl. Indonesian).
3. **Later:** `similarity` retrieval + `doc_qa`, `summarize`, `extract`. Client integrations happen in client repos.

---

## 9. Open Decisions (owner)

1. **Final local models and hardware** for each role (Qwen-family is the current candidate), and where they're hosted. This includes the embedder and its vector dimension (plan O1).
2. **Quality thresholds** for using output without human review: answer-key correctness, grounding-gate recall, duplicate rate, and Indonesian parity (plan O2).
3. **PDF library licence:** AGPL PyMuPDF, a commercial PyMuPDF licence, or a permissive alternative (plan O3). The stack line in §6.1 and the parse step in §6.5 name PyMuPDF/Docling only until this is decided.
4. **Golden-set ownership:** who writes and clears the Indonesian golden set, and who does the human audit sample (plan O8).

## 10. Left to the Builder

- Chunk sizes, topic-merge threshold, coverage minimum per group, retry/backoff values, timeouts (all tuned with evals).
- Queue library, PDF parser, HNSW parameters, object storage backend (local disk or S3-compatible).
- Deployment shape (API vs. worker scaling).

---

## Amendments applied 2026-11-15

Owner-approved amendments from `docs/plans/2026-11-15-phase-1-2-implementation.md` §4, written into the sections above. All of them change the unreleased v1 draft, so none is breaking.

| # | Change | Sections |
|---|---|---|
| A1 | `client_app` and `api_key` are control-plane tables without `namespace_id`; `namespace` has RLS on `client_app_id` | §6.3 |
| A2 | Webhook secret stored encrypted; `api_key.key_prefix` | §6.3, §6.10 |
| A3 | `document.indexed_content_hash`, `document.index_error`; `chunk.collection_id`, `chunk.content_hash` | §6.3, §6.5 |
| A4 | `usage_event.job_id` nullable, plus `document_id`, with exactly one set; indexing calls are metered | §6.3, §6.5, §6.9 |
| A5 | Webhook v1 payload, signature header format, at-least-once delivery with `delivery_id` | §6.7 |
| A6 | Idempotency: same namespace → `200`; other namespace or different body → `409 idempotency_key_conflict` | §6.3, §6.7, §7 |
| A7 | Optional pipeline `prevalidate` at submission → `422 invalid_job_input` | §6.7 |
| A8 | `415 unsupported_media_type`, `429 rate_limited` + `Retry-After`, `503` on `/readyz` | §6.4, §6.12, §7 |
| A9 | `PUT document` returns `200 {document_key, status, outcome}` | §6.4 |
| A10 | Content comes from inline `content` or exactly one file | §6.4 |
| A11 | Assessment `difficulty` enum and per-question field; single `{{blank}}`; answer normalization; `path_prefix` per collection; `question_count` max | §6.8 |
| A12 | Orphaned topics hidden; unknown targeted topics dropped, all-unknown fails | §6.4, §6.6, §7 |
| A13 | `coverage` overflow: represent what fits, rotate, report `uncovered_group_keys` | §6.6 |
| A14 | No `core/embeddings` module; the embedder lives in `core/llm` | §5, §6.1, §6.9 |

Owner decisions recorded the same day as D10–D15 (§3): plan O4 (freeze), O5 (retention), O6 (usage reporting), O7 (rates are config), O10 (CLI-only provisioning), O11 (async purge). Plan O1, O2, O3, O8, O9 remain open (§9).

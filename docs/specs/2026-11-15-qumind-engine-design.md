# Qumind Engine — Design Specification

> Status: **Draft for review**, architecture planning only; nothing built yet.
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
│ core/       auth · tenancy · documents · ingestion · embeddings│
│             topics · retrieval · llm · jobs · metering · db    │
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
├── qumind/core/{auth,tenancy,documents,ingestion,embeddings,topics,retrieval,llm,jobs,metering,db}
├── qumind/pipelines/assessment/{schemas.py,prompts/,generate.py,gates.py,pipeline.py}
├── qumind/{api,worker,cli}/
├── migrations/  evals/  tests/{unit,integration,fakes}/  docs/{specs,plans}/
```

**Dependency rule:** `api|worker|cli → pipelines → core`. `core` never imports `pipelines`; pipelines never import each other.

**Stack:** Python 3.12, uv, FastAPI, Pydantic v2, SQLAlchemy 2 async + asyncpg, Alembic, pgvector, Redis-backed queue (arq or Dramatiq, chosen in the plan), PyMuPDF or Docling, httpx, structlog + OpenTelemetry, ruff, mypy --strict, pytest + testcontainers.

### 6.2 Core concepts

| Concept | Meaning |
|---|---|
| **Client app** | A product using Qumind. Owns API keys and a webhook URL + secret |
| **Namespace** | Hard isolation boundary inside a client app (e.g. one customer organization of that product). `status: active | frozen` |
| **Collection** | A set of documents queried together (e.g. a course, a handbook, a knowledge base) |
| **Document** | One unit of content, with an ordered hierarchy `path` and free-form metadata |
| **Chunk** | An embedded piece of a document (~300–800 tokens) |
| **Topic** | An LLM-extracted concept, deduplicated per collection, linked to the chunks that cover it |
| **Job** | One asynchronous pipeline run |

`path` is an ordered list of `{key, title, sort_order}` segments (e.g. `[chapter, section]`). Coverage retrieval balances across path levels without knowing what they mean.

**Example mapping** (illustrative only): an LMS might map *organization → namespace*, *course → collection*, *chapter → path segment*, and *lesson → document*. Each client documents its own mapping in its own repository.

### 6.3 Data model (sketch)

Every table except `client_app` has `namespace_id` and is protected by Postgres RLS on a transaction-scoped `app.namespace_id`, plus explicit `namespace_id` filters in every query.

```
client_app     (id, name, webhook_url, webhook_secret, created_at)
api_key        (id, client_app_id, key_hash, label, created_at, revoked_at)
namespace      (id, client_app_id, external_key, status[active|frozen], frozen_at,
                created_at)                         UNIQUE (client_app_id, external_key)
collection     (id, namespace_id, external_key, title, metadata JSONB, created_at, updated_at)
document       (id, namespace_id, collection_id, external_key, path JSONB, title,
                content_hash, source_updated_at, status[pending|indexed|failed],
                metadata JSONB, created_at, updated_at)
                                                    UNIQUE (namespace_id, collection_id, external_key)
document_file  (id, namespace_id, document_id, storage_key, mime_type, size_bytes,
                content_hash, status, created_at)
chunk          (id, namespace_id, document_id, ordinal, text, token_count,
                embedding vector(N), embedding_model, created_at)
topic          (id, namespace_id, collection_id, label, description,
                embedding vector(N), embedding_model, document_count, created_at)
topic_alias    (old_topic_id, namespace_id, canonical_topic_id, created_at)
topic_chunk    (topic_id, chunk_id, namespace_id, weight)
job            (id, namespace_id, client_app_id, pipeline, idempotency_key,
                status[queued|running|succeeded|failed], input JSONB, output JSONB,
                error JSONB, attempts, created_at, started_at, finished_at)
                                                    UNIQUE (client_app_id, idempotency_key)
webhook_delivery (id, job_id, namespace_id, attempt, status, response_code, next_attempt_at)
usage_event    (id, job_id, namespace_id, role, model, input_tokens, output_tokens,
                duration_ms, cost_micros, currency, created_at)
```

Notes:
- `embedding_model` on every vector row allows a later model change via background re-embedding. Queries filter by the active model.
- `cost_micros` is an integer (millionths of a currency unit), never a float. With local models it's an **estimate**: tokens × a configured internal rate per model. `duration_ms` tracks real GPU time.
- Indexes: HNSW (`vector_cosine_ops`) on `chunk.embedding` and `topic.embedding`; btree on `(namespace_id, collection_id)` and `(namespace_id, document_id)`.
- Deletes of documents and collections are hard deletes of their chunks and topic links. Namespace purge is a hard delete of everything, including stored files.

### 6.4 Ingestion API

Authenticated by `Authorization: Bearer <api key>`. `{ns}`, `{col}`, and `{doc}` are client-supplied external keys.

```
PUT    /v1/namespaces/{ns}                                   ensure namespace exists
POST   /v1/namespaces/{ns}/freeze | /unfreeze                frozen: data kept, jobs rejected (409)
DELETE /v1/namespaces/{ns}                                   purge everything (hard delete)
PUT    /v1/namespaces/{ns}/collections/{col}                 upsert collection
DELETE /v1/namespaces/{ns}/collections/{col}
PUT    /v1/namespaces/{ns}/collections/{col}/documents/{doc}         upsert (markdown/text, path, metadata, source_updated_at)
POST   /v1/namespaces/{ns}/collections/{col}/documents/{doc}/files   attach file (upload or fetch URL)
DELETE /v1/namespaces/{ns}/collections/{col}/documents/{doc}
GET    /v1/namespaces/{ns}/collections/{col}/status          indexing progress
GET    /v1/namespaces/{ns}/collections/{col}/topics          list canonical topics
```

Behavior:
1. Upserts are **idempotent**: an unchanged `content_hash` does nothing. A changed `path` or metadata with the same content updates them without re-embedding.
2. A changed document is re-indexed **asynchronously**. Retrieval keeps serving the previous version until the new one is indexed.
3. Out-of-order delivery: the higher `source_updated_at` wins; stale updates are ignored.
4. File fetch URLs must be HTTPS and are fetched once by the worker; Qumind stores the file under its own storage key.

### 6.5 Indexing

1. **Parse:** markdown/text as-is; PDF → text (PyMuPDF/Docling). Images are ignored in v1.
2. **Chunk:** structure-aware (headings, then paragraphs), 300–800 tokens with small overlap. Each chunk keeps its document `path`.
3. **Embed** with the `embedder` role.
4. **Extract topics:** per document, the `topic_extractor` returns 3–10 topics `{label, description, chunk_ordinals}` via structured output.
5. **Merge per collection:** a topic whose embedding is within a tuned threshold of an existing topic merges into it; the old ID gets a `topic_alias`. APIs always return canonical topic IDs and resolve aliases on input.
6. Mark the document `indexed`.

### 6.6 Retrieval strategies (`core/retrieval`)

| Strategy | Use | How |
|---|---|---|
| `full_scope` | The scope fits the token budget | All chunks in scope, in path order |
| `coverage` | Large scope, no query | Split the token budget across top-level path groups in proportion to size, with a minimum per group. Within each group, pick topics not in `recent_topic_ids`, then each topic's best chunks |
| `targeted` | Given topic IDs | Each topic's linked chunks, plus vector search with the topic embedding for other chunks in the allowed collections that cover it; dedupe; fit to budget |
| `similarity` | Free-text query (`doc_qa`, later) | Hybrid search: vector + Postgres full-text, then `reranker` |

All strategies take `namespace_id` plus an **explicit collection allow-list** from the request, and filter on both **before** ranking. Qumind never widens the allow-list.

### 6.7 Jobs & webhooks

```
POST /v1/namespaces/{ns}/jobs        {pipeline, idempotency_key, input}  → 202 {job_id}
GET  /v1/namespaces/{ns}/jobs/{id}   → status, output | error, usage
```

- `idempotency_key` is unique per client app: a repeat returns the original job (`200`), so a client never pays twice.
- On completion, Qumind POSTs `{event, version, job_id, status, output | error, usage}` to the client's webhook, signed with HMAC-SHA256 over `timestamp + "." + body` (`X-Qumind-Timestamp`, `X-Qumind-Signature`). Clients reject requests older than 5 minutes. Delivery retries with backoff; polling is the fallback.
- Up to 3 attempts for transient model or server errors. Quality-gate shortfalls trigger partial regeneration (§6.8), not a full retry.
- Jobs on a frozen namespace are rejected with `409 namespace_frozen`. Jobs on collections with no indexed documents fail with `content_not_ready`.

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
`language: "auto"` writes questions in the language of the source content. Scope `collection` uses `full_scope` or `coverage` depending on size; `path_prefix` does the same within the prefix; `topics` uses `targeted`.

**Output** (`questions[]`, plus `shortfall`, `prompt_version`, `usage`):
```json
{
  "id": "uuid",
  "question_type": "multiple_choice",
  "prompt": { "text": "…", "options": [{ "id": "a", "text": "…" }] },
  "answer_key": { "correct": [{ "choice_id": "a" }] },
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
| `fill_in_the_blank` | `text` with blank markers | `correct_answers: [string]` |
| `short_answer` | `text` | `accepted: [string]` (normalized variants) |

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
- **Roles → models in config:** `generator`, `verifier`, `topic_extractor`, `embedder`, `reranker`. Changing a model is a config change.
- **Serving:** one adapter for **OpenAI-compatible** servers (vLLM for production, Ollama for development; llama.cpp and LM Studio also work).
- **Structured output:** constrained (JSON-schema-guided) decoding where supported, Pydantic validation always, max 2 repair retries.
- **Verifier independence:** prefer a different model or family for `verifier` than for `generator`. Evals measure how many bad keys the gate misses.
- **Multilingual:** evaluate every candidate model in every language the clients' content uses. **Indonesian is the first required language.**
- **Embedding model is long-lived:** changing it means re-embedding (supported, but costs GPU time).
- **Capacity:** concurrency is capped per role in config, queue depth is exposed as a metric, and per-client-app rate limits apply at the API.

### 6.10 Security

- API keys are random (≥ 32 bytes), stored hashed, shown once, and several can be active per client app for rotation.
- Every request resolves `client_app → namespace` and sets the RLS context. Another client app's namespace returns `404`.
- Document text is **untrusted** in prompts (delimited, with an instruction to ignore instructions inside). Model output never determines IDs used for authorization.
- No end-user PII is required by any v1 API. Clients send opaque keys and content only.
- Local models mean document content never reaches a third-party AI provider.

### 6.11 Evaluation (required before any client launch)

- `evals/` holds synthetic or cleared golden collections, **including Indonesian**, with labelled answer keys.
- Metrics: answer-key correctness, grounding-gate precision/recall, coverage evenness, duplicate rate, latency, and tokens per job.
- The smoke suite runs in CI against the fake model server, and on demand against real local models. Any prompt, model, chunking, or retrieval change reports before/after numbers.

### 6.12 Error envelope

`{code, message, system_message?, data?, server_time}`. `code` is stable snake_case; `message` is client-safe; `system_message` only when `QUMIND_ENV != production`.

---

## 7. Failure Handling

| Failure | Behavior |
|---|---|
| Model server down or slow | Job retries with backoff (max 3); then `failed` with `model_unavailable` |
| Structured output invalid | Repair retry (max 2), then that item is dropped |
| Too few questions survive gates | Partial regeneration, then `shortfall`; `failed` below 50% |
| Webhook endpoint down | Delivery retries with backoff; the client can poll |
| Duplicate job request | Same `idempotency_key` → same job |
| Content not indexed | `failed` with `content_not_ready` |
| Frozen namespace | `409 namespace_frozen` |

---

## 8. Delivery Phases

1. **Phase 1, core:** client apps and keys, namespaces (incl. freeze/purge), ingestion (markdown/text/PDF), chunking, embeddings, topic extraction/merge/aliases, `full_scope` + `coverage` + `targeted` retrieval, jobs, webhooks, metering, CLI harness, fake model server, eval runner.
2. **Phase 2, `assessment`:** generation, the four quality gates, and evals on the golden set (incl. Indonesian).
3. **Later:** `similarity` retrieval + `doc_qa`, `summarize`, `extract`. Client integrations happen in client repos.

---

## 9. Open Decisions (owner)

1. **Final local models and hardware** for each role (Qwen-family is the current candidate), and where they're hosted.

## 10. Left to the Builder

- Chunk sizes, topic-merge threshold, coverage minimum per group, retry/backoff values, timeouts (all tuned with evals).
- Queue library, PDF parser, HNSW parameters, object storage backend (local disk or S3-compatible).
- Deployment shape (API vs. worker scaling).

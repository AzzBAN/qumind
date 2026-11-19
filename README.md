# Qumind

**A general-purpose, self-hosted AI engine for document ingestion, coverage-aware RAG retrieval, and verifiable structured generation behind a versioned `/v1` HTTP API.**

Qumind runs entirely on **local, self-hosted models** (via OpenAI-compatible servers such as vLLM or Ollama) so document text never leaves your infrastructure. Client applications push their documents into Qumind and compose generic AI building blocks—keeping all product logic, user data, permissions, and billing cleanly inside the client app.

> **Status (`v0.1.0`, pre-release):** The Phase 1 core engine (multi-namespace tenancy, document ingestion/fetching, two-layer chunk & topic indexing, async jobs, HMAC webhooks, metering, CLI harness, evals, and Docker stack), the synchronous retrieval route (`POST /v1/namespaces/{namespace}/retrievals`), and the `grounding_check` pipeline are implemented. The remaining Phase 2 building blocks (`grounded_generation` and `similarity/pairs`) are in active development.

---

## Background

Teams building document-grounded AI features repeatedly hit the same four walls:

1. **Data sovereignty and vendor lock-in:** Sending proprietary, regulated, or customer-owned documents to third-party hosted LLM APIs is often unacceptable for compliance or cost predictability.
2. **Naive top-k RAG fails on whole-corpus tasks:** Plain vector similarity requires a free-text query and clusters on whatever matches best, silently skipping large sections of a handbook, repository, or curriculum whenever you need *even coverage* across the whole collection.
3. **Unverified LLM output cannot be trusted in production:** Raw model generations can hallucinate facts, fabricate citations, leak instructions embedded in untrusted documents, or bleed context across customer boundaries.
4. **Rebuilding AI plumbing per product:** Every application ends up re-implementing parsing, chunking, topic extraction, tenant isolation, async job queues, retries, signed webhooks, rate limits, and token metering from scratch.

Qumind solves this with a strict ownership boundary:

- **Your client app** decides *who* can do *what*, owns domain-specific logic and UX, stores end-user data, and handles billing.
- **Qumind** owns document ingestion, two-layer indexing (chunks + topics), retrieval strategies, grounded generation, verification, multi-tenant isolation, and per-call metering—without knowing anything about your product's domain.

---

## What Problems Qumind Solves

Qumind exposes composable, domain-neutral primitives that power a wide range of document-grounded products:

| Problem / Use Case | How Qumind Solves It | Building Blocks Used |
|---|---|---|
| **Balanced content generation across large corpora** | Splits token budgets proportionally across top-level document path groups, rotates away from `recent_topic_ids`, and generates structured items that cite their exact source chunks. | `coverage` retrieval + `grounded_generation` |
| **Concept-targeted synthesis & remediation** | Extracts and deduplicates canonical topics per collection (with alias resolution), then retrieves both topic-linked chunks and semantically related chunks within an explicit allow-list. | Topic index + `targeted` retrieval |
| **Trustworthy, cited structured extraction & generation** | Validates every generated item against a strict client-supplied JSON Schema, verifies `source_chunk_ids` against the supplied task chunks, derives `topic_ids` and `document_keys` from the database, and runs an independent verifier by default. | `grounded_generation` |
| **Automated policy, SOP & fact verification** | Checks claims solely against specified source chunk IDs and returns structured verdicts (`supported`, `unsupported`, `insufficient`) plus relied-on chunk IDs. | `grounding_check` |
| **Near-duplicate detection** | Computes cosine similarity pairs over client-supplied texts using the active local embedding model so client apps can apply their own dedup thresholds. | `similarity/pairs` |
| **Multi-tenant SaaS AI with hard isolation** | Isolates every customer workspace in its own namespace with explicit `namespace_id` + allow-list filtering, PostgreSQL Row-Level Security (RLS), freeze controls, and auditable asynchronous hard purge. | Tenancy (`namespaces`, `freeze`, `purge`) |

### Generic Domain Mapping

Because Qumind is product-agnostic, each client maps its own data model onto Qumind's generic hierarchy:

```text
Client App  ──▶  Namespace  ──▶  Collection  ──▶  Document (with ordered `path`)  ──▶  Chunks & Topics
```

Illustrative mappings:
- **SaaS Knowledge Platform:** Customer organization → `namespace`, workspace or handbook → `collection`, folder/section tree → `path`, page or PDF → `document`.
- **Training / Enablement Product:** Client organization → `namespace`, catalog or course → `collection`, unit/section hierarchy → `path`, reading material → `document`.
- **Compliance & Operations Tool:** Legal entity → `namespace`, policy library → `collection`, domain/category tree → `path`, SOP or regulation PDF → `document`.

---

## Key Features

### Document Ingestion & Two-Layer Indexing
- **Multiple input modes:** Push Markdown or plain text inline (`PUT`), attach files via multipart upload (`POST .../files`), or let Qumind fetch public HTTPS URLs asynchronously (`POST .../files/fetch`) through an SSRF egress guard. Native Markdown/plain text parsing and PDF text extraction (`pypdfium2`).
- **Safe, idempotent updates:** Content hashing avoids redundant re-embedding; `source_updated_at` ignores stale out-of-order updates; re-indexing runs asynchronously while the previously indexed version continues serving until an atomic swap commits.
- **Two-layer index (chunks + topics):** Structure-aware chunking (headings, then paragraphs, preserving document `path`), vector embeddings in `pgvector` (HNSW), and LLM-extracted canonical topics deduplicated per collection with `topic_alias` resolution.

### Four Generic Building Blocks (`/v1`)
1. **Retrieve Chunks (`POST /v1/namespaces/{namespace}/retrievals`, sync — *implemented*):** Supports `auto` (picks `full_scope` when it fits, otherwise `coverage`), `full_scope`, `coverage`, and `targeted` strategies. Filters by namespace and explicit `collection_keys` allow-list before ranking, enforces strict `token_budget` caps without silent truncation, and returns canonical `topic_ids` plus optional `text`.
2. **Grounded Structured Generation (`grounded_generation` job — *in progress*):** Accepts a restricted JSON Schema and delimited task instructions alongside `chunk_ids`. Qumind owns every system prompt, loads chunk text itself, enforces valid `source_chunk_ids`, derives `topic_ids` and `document_keys` from the database, drops invalid/uncited items with reason codes, and verifies each item inline by default (`verification: "required"` or `"none"`).
3. **Grounding Verification (`grounding_check` job — *implemented*):** Batched claim verification against explicit `chunk_ids`, returning `supported`, `unsupported`, or `insufficient` verdicts and validated `relied_on_chunk_ids`.
4. **Similarity Scoring (`POST /v1/namespaces/{namespace}/similarity/pairs`, sync — *in progress*):** Cosine similarity scoring over the active local embedding model for client-side deduplication, without storing or logging submitted texts.
- **Planned later:** Free-text hybrid `similarity` retrieval (vector + full-text + `reranker`) and higher-level pipelines (`doc_qa`, `summarize`, `extract`).

### 100% Local, Role-Based Model Gateway
- Routes model calls by **role** (`generator`, `verifier`, `topic_extractor`, `embedder`, `reranker`) to self-hosted OpenAI-compatible inference servers (vLLM for production GPUs, Ollama for local dev).
- Never calls hosted LLM or embedding APIs—zero external AI SDK dependencies.
- Constrained JSON-schema decoding where supported, strict Pydantic validation with bounded repair retries, per-role concurrency caps, and support for pairing an independent `verifier` model with `generator`.
- Multilingual evaluation built in from the start (English and Indonesian).

### Multi-Namespace Isolation & Data Lifecycle
- **Defense in depth:** Every query filters explicitly by `namespace_id` (and collection allow-list before vector ranking), backed by PostgreSQL Row-Level Security (RLS) failing closed when unset and separated DB roles (`qumind_app`, `qumind_owner`, `qumind_sweeper`).
- **Opaque tenancy boundaries:** Another client app's namespace (or a namespace being purged) always returns `404`.
- **Freeze & async hard purge:** Freezing a namespace rejects new jobs (`409 namespace_frozen`) while letting in-flight jobs finish and ingestion continue. Deleting a namespace (`202`) cancels queued work, halts running jobs at step boundaries, fences writes via `FOR SHARE` / `FOR UPDATE`, and hard-deletes all database rows and stored files.

### Security by Design
- **CLI-only provisioning:** Client apps, hashed API keys (with rotation and non-secret prefixes), and encrypted webhook secrets are managed solely via the operator CLI—never exposed on the public HTTP API.
- **Prompt-injection & schema controls:** Qumind owns every system prompt. Source chunks and client instructions are wrapped in neutralized delimiters, and client JSON Schemas are restricted to a safe, bounded subset (size, depth, and node limits; no `$ref`, regex `pattern`, or combinators).
- **SSRF egress guard:** Every server-side HTTP request (URL file fetches and webhook deliveries) enforces HTTPS-only, port allow-lists, DNS-pinned IP validation rejecting non-public addresses, manual redirect re-validation (max 3 hops), streaming byte caps, and strict deadlines.

### Async Operations, Webhooks & Metering
- **Idempotent async jobs:** Redis-backed (`arq`) worker queue with client-app-scoped `idempotency_key`, bounded transient retries, and step-boundary cancellation.
- **Signed webhooks + polling fallback:** At-least-once `job.completed` deliveries signed with HMAC-SHA256 (`X-Qumind-Timestamp`, `X-Qumind-Signature`) and reusable `delivery_id` for client deduplication.
- **Metering & observability:** Records a `usage_event` ledger row for every model call (including failed attempts and indexing calls) with token counts, latency, and integer `cost_micros`. Structured JSON logging (`structlog`), per-client-app rate limiting (`429` with `Retry-After`), and optional OpenTelemetry OTLP traces and queue-depth metrics.

---

## Architecture & Core Concepts

```text
┌───────────────────── Client App (your product) ─────────────────────┐
│ owns users, permissions, domain logic, end-user data, billing       │
│ maps product data ──▶ namespaces / collections / paths / documents  │
└──────────────┬───────────────────────────────────────▲──────────────┘
               │ REST API (/v1, Bearer API key)        │ HMAC webhooks
               ▼                                       │ (results + usage)
┌────────────────────────────── Qumind ───────────────────────────────┐
│ api/ (FastAPI /v1)      worker/ (arq consumers)      cli/ (admin &  │
│                                                      local harness) │
│ pipelines/  grounding_check · grounded_generation (in progress)     │
│             later: doc_qa · summarize · extract                     │
│ core/       auth · tenancy · documents · ingestion · topics         │
│             retrieval · grounding · similarity · llm · jobs         │
│             metering · net (egress guard) · db                      │
│ storage:    PostgreSQL + pgvector · Redis · local/object file store │
│ models:     local OpenAI-compatible servers (vLLM / Ollama)         │
└─────────────────────────────────────────────────────────────────────┘
```

| Concept | Meaning |
|---|---|
| **Client app** | A product using Qumind. Owns API keys and an optional webhook URL + signing secret. |
| **Namespace** | Hard tenant isolation boundary inside a client app (`active` or `frozen`; internally `purging` during async delete). |
| **Collection** | A logical group of documents queried together via an explicit allow-list. |
| **Document** | One unit of content (Markdown, plain text, or PDF) with an ordered hierarchy `path` and metadata. |
| **Chunk** | An embedded segment of a document (~300–800 tokens) tied to the document's served version hash. |
| **Topic** | An LLM-extracted concept deduplicated per collection, linked to chunks, with alias resolution. |
| **Job** | One asynchronous pipeline run tracked by `job_id` and `idempotency_key`. |

**Tech stack:** Python 3.12 (`uv`), FastAPI, Pydantic v2, PostgreSQL + `pgvector` (SQLAlchemy 2 async + `asyncpg` + hand-written Alembic migrations), Redis (`arq`), `pypdfium2`, `markdown-it-py`, `httpx`, `structlog`, OpenTelemetry, `ruff`, `mypy --strict`, `pytest` + `testcontainers`.

---

## How to Use It

### Prerequisites

- **Docker & Docker Compose** (for running the full local stack)
- **A local OpenAI-compatible model server** (Ollama via `--profile dev-models`, vLLM via `--profile gpu`, or an existing local server)
- **Python 3.12 + [`uv`](https://docs.astral.sh/uv/)** (optional, for running the local CLI harness, tests, or evals directly on the host)

### 1. Configure and Start the Stack (Docker Compose)

Create your local `.env` from `.env.example`:

```bash
cp .env.example .env
```

Set the required secrets and model configuration in `.env`:

- `QUMIND_API_KEY_PEPPER`: any strong random string for keying API-key hashes.
- `QUMIND_SECRET_ENCRYPTION_KEY`: URL-safe base64 of 32 random bytes:
  ```bash
  python3 -c "import os,base64;print(base64.urlsafe_b64encode(os.urandom(32)).decode())"
  ```
- **Model roles** (both `api` and `worker` require the `embedder` role at startup, and indexing requires `topic_extractor` for topic extraction):
  ```dotenv
  QUMIND_EMBEDDING_DIMENSIONS=1024

  # Example targeting the bundled Ollama service (--profile dev-models):
  QUMIND_MODELS__EMBEDDER__BASE_URL=http://ollama:11434/v1
  QUMIND_MODELS__EMBEDDER__MODEL=<your-local-embedding-model>

  QUMIND_MODELS__TOPIC_EXTRACTOR__BASE_URL=http://ollama:11434/v1
  QUMIND_MODELS__TOPIC_EXTRACTOR__MODEL=<your-local-chat-model>
  ```
  *(Make sure `QUMIND_EMBEDDING_DIMENSIONS` matches the vector size returned by your embedding model, and pull/load your chosen models in Ollama or set `QUMIND_VLLM_MODEL` for vLLM.)*

Start the stack and verify health:

```bash
# Start Postgres+pgvector, Redis, one-shot Alembic migration, API, and worker
docker compose up -d --build

# Optional: start bundled local model serving
docker compose --profile dev-models up -d   # Ollama (CPU/dev)
# or:
docker compose --profile gpu up -d          # vLLM (NVIDIA GPU; requires QUMIND_VLLM_MODEL)

# Check liveness and readiness
curl -fsS http://localhost:8000/healthz
curl -fsS http://localhost:8000/readyz
```

### 2. Provision a Client App & API Key (Operator CLI)

Client apps and API keys are provisioned only via the privileged operator CLI (never over `/v1`):

```bash
# Create a client app (note the printed client_app_id)
docker compose --profile admin run --rm admin client-app create --name "my-product"

# Create an API key (shown once — save it immediately)
docker compose --profile admin run --rm admin api-key create \
  --client-app <CLIENT_APP_ID> \
  --label "local-dev"

# Optional: configure a public HTTPS webhook endpoint (returns a signing secret once)
docker compose --profile admin run --rm admin client-app set-webhook \
  --client-app <CLIENT_APP_ID> \
  --url "https://example.com/webhooks/qumind"
```

> **Note:** Webhooks enforce the public-HTTPS egress guard in every environment (no plain HTTP or loopback targets). See [docs/ops-containers.md](docs/ops-containers.md) for using an HTTPS tunnel during local development.

### 3. Push Documents & Retrieve via the HTTP API (`/v1`)

Export your API key and base URL:

```bash
export QUMIND_URL="http://localhost:8000"
export QUMIND_API_KEY="<paste-api-key-here>"
```

**Ensure a namespace and create a collection:**

```bash
curl -fsS -X PUT "$QUMIND_URL/v1/namespaces/acme" \
  -H "Authorization: Bearer $QUMIND_API_KEY"

curl -fsS -X PUT "$QUMIND_URL/v1/namespaces/acme/collections/handbook" \
  -H "Authorization: Bearer $QUMIND_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"title": "Company Handbook"}'
```

**Upsert a document (inline Markdown with hierarchy `path`):**

```bash
curl -fsS -X PUT "$QUMIND_URL/v1/namespaces/acme/collections/handbook/documents/onboarding" \
  -H "Authorization: Bearer $QUMIND_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Onboarding Guide",
    "path": [
      {"key": "getting-started", "title": "Getting Started", "sort_order": 0}
    ],
    "content": "# Onboarding\n\nAll new engineers complete security training during week one."
  }'
```

*(You can also attach a PDF or text file via `POST .../documents/{document}/files` multipart upload, or queue an HTTPS fetch via `POST .../documents/{document}/files/fetch` with `{"url": "https://..."}`.)*

**Check indexing progress and extracted canonical topics:**

```bash
curl -fsS "$QUMIND_URL/v1/namespaces/acme/collections/handbook/status" \
  -H "Authorization: Bearer $QUMIND_API_KEY"

curl -fsS "$QUMIND_URL/v1/namespaces/acme/collections/handbook/topics" \
  -H "Authorization: Bearer $QUMIND_API_KEY"
```

**Retrieve chunks (sync):**

```bash
curl -fsS -X POST "$QUMIND_URL/v1/namespaces/acme/retrievals" \
  -H "Authorization: Bearer $QUMIND_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "collection_keys": ["handbook"],
    "strategy": "auto",
    "token_budget": 6000,
    "include_text": true
  }'
```

Use `"strategy": "coverage"` with `"recent_topic_ids": [...]` to rotate coverage across large collections, or `"strategy": "targeted"` with `"topic_ids": ["<topic-uuid>"]` to focus on specific topics.

**Submit and poll an asynchronous pipeline job:**

```bash
curl -fsS -X POST "$QUMIND_URL/v1/namespaces/acme/jobs" \
  -H "Authorization: Bearer $QUMIND_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "pipeline": "<registered-pipeline-name>",
    "idempotency_key": "req-2026-11-19-001",
    "input": {}
  }'

# Poll status, output/error, and per-attempt usage report
curl -fsS "$QUMIND_URL/v1/namespaces/acme/jobs/<JOB_ID>" \
  -H "Authorization: Bearer $QUMIND_API_KEY"
```

### 4. Try Locally Without a Client App (CLI Harness)

Qumind ships with an in-process local harness (`qumind-cli`) and sample documents in English (`samples/en/handbook`) and Indonesian (`samples/id/panduan`). With Postgres and your configured local model servers running (no Redis or separate worker process required):

```bash
uv sync

# Ingest sample documents into a local dev client app / namespace
uv run qumind-cli ingest ./samples/en/handbook

# Inspect extracted canonical topics (use the printed client_app_id)
uv run qumind-cli topics --client-app <CLIENT_APP_ID>

# Inspect coverage-aware retrieval output
uv run qumind-cli retrieve \
  --client-app <CLIENT_APP_ID> \
  --strategy coverage \
  --budget-tokens 4000
```

### 5. Local Development, Tests & Evals

Unit tests and CI evals use a built-in fake OpenAI-compatible model server—no GPU or external APIs required.

```bash
uv sync
uv run ruff format --check . && uv run ruff check .
uv run mypy qumind
uv run pytest                                          # unit tests (fake model server)
uv run pytest -m integration                           # Postgres+pgvector via testcontainers
uv run python -m evals.run --suite smoke --models fake # quality eval smoke suite
```

---

## API Surface Summary

All `/v1` routes require `Authorization: Bearer <api_key>` and return errors in the standard envelope `{code, message, system_message?, data?, server_time}`.

| Group | Endpoint | Purpose |
|---|---|---|
| **Health** | `GET /healthz`, `GET /readyz` | Liveness and dependency readiness probes |
| **Namespaces** | `PUT /v1/namespaces/{namespace}` | Ensure namespace exists |
| | `POST /v1/namespaces/{namespace}/freeze` \| `/unfreeze` | Block/allow new jobs while keeping data and ingestion active |
| | `DELETE /v1/namespaces/{namespace}` | Asynchronous hard purge (`202`) |
| **Collections** | `PUT` / `DELETE /v1/namespaces/{namespace}/collections/{collection}` | Upsert or hard-delete a collection |
| | `GET /v1/namespaces/{namespace}/collections/{collection}/status` | Document/chunk/topic indexing counts |
| | `GET /v1/namespaces/{namespace}/collections/{collection}/topics` | Cursor-paginated canonical topics |
| **Documents** | `PUT` / `DELETE /v1/namespaces/{namespace}/collections/{collection}/documents/{document}` | Idempotent document upsert or hard delete |
| | `POST .../documents/{document}/files` | Attach a file (multipart upload) |
| | `POST .../documents/{document}/files/fetch` | Fetch a file from a public HTTPS URL |
| **Retrieval** | `POST /v1/namespaces/{namespace}/retrievals` | Sync chunk retrieval (`auto`, `full_scope`, `coverage`, `targeted`) |
| **Jobs** | `POST /v1/namespaces/{namespace}/jobs` | Submit an idempotent async pipeline job (`202`, or `200` on repeat) |
| | `GET /v1/namespaces/{namespace}/jobs/{job_id}` | Poll job status, output/error, and metering report |
| **Similarity** | `POST /v1/namespaces/{namespace}/similarity/pairs` | *(In progress)* Sync cosine similarity scoring for dedup |

---

## Further Reading

- [Design Specification](docs/specs/2026-11-15-qumind-engine-design.md) — full architecture, data model, security, failure handling, and design decisions
- [Building Blocks Specification](docs/specs/2026-11-19-option-b-primitives.md) — contracts and threat model for the four v1 primitives
- [OpenAPI v1 Snapshot](docs/openapi/v1.json) — committed machine-readable HTTP contract
- [Webhook v1 Schema](docs/webhooks/v1.json) — committed webhook payload schema
- [Containers, Compose & CI Guide](docs/ops-containers.md) — database roles, credential scoping, local webhooks, and CI gates
- [Environment Configuration Reference](.env.example) — all `QUMIND_*` variables and defaults

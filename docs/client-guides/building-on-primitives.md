# Building Client Applications on Qumind Primitives

> Contract guide for client authors targeting `/v1` (`docs/openapi/v1.json`, `docs/webhooks/v1.json`).
> Product-specific integrations and domain mappings (such as Quanziz's integration) live in their own client repositories, never in Qumind.

---

## 1. Overview of the Four Primitives

Qumind is a general-purpose, self-hosted AI engine (ingestion → retrieval → grounded generation → verification → similarity). It exposes four product-neutral building blocks scoped under `/v1/namespaces/{namespace}`:

| # | Primitive | Endpoint / Pipeline | Execution | Model Role(s) | Purpose |
|---|---|---|---|---|---|
| P1 | **Retrieve chunks** | `POST /v1/namespaces/{namespace}/retrievals` | Sync (no `idempotency_key`) | None (stored vectors + SQL) | Select bounded chunks by scope (`auto`, `full_scope`, `coverage`, `targeted`) with canonical `topic_ids` and optional text. |
| P2 | **Grounded structured generation** | `POST /v1/namespaces/{namespace}/jobs` (`pipeline: "grounded_generation"`) | Async job | `generator` or `verifier`, plus `verifier` for inline check | Generate structured JSON items matching a restricted client `schema`, citing `source_chunk_ids`, with DB-derived provenance and optional inline verification. |
| P3 | **Grounding verification** | `POST /v1/namespaces/{namespace}/jobs` (`pipeline: "grounding_check"`) | Async job | `verifier` | Verify a batch of claims against explicit chunk IDs (`supported`, `unsupported`, or `insufficient`). |
| P4 | **Similarity scoring** | `POST /v1/namespaces/{namespace}/similarity/pairs` | Sync (no `idempotency_key`) | `embedder` | Embed client-supplied texts and return pairwise cosine similarity pairs above `min_score` for deduplication or matching. |

### Shared Conventions

- **Authentication:** Every `/v1` request requires `Authorization: Bearer <api_key>`.
- **External keys:** `namespace`, collection keys, and document keys must match `^[A-Za-z0-9][A-Za-z0-9._:~-]{0,254}$` (1–255 ASCII characters, case-sensitive).
- **Namespace isolation:** Every operation is scoped to `{namespace}` under your client app. Another client app's namespace, or a namespace currently being purged, returns `404 namespace_not_found` (never `403`).
- **Collection allow-list:** P1, P2, and P3 accept `collection_keys`. Any unknown key fails the entire request (`422`); Qumind never widens or silently shrinks the allow-list.
- **How clients compose them:** A typical client orchestrator runs P1 to slice indexed content into bounded task contexts → submits P2 (`grounded_generation`) to produce cited structured items → optionally runs P3 (`grounding_check`) or custom P2 verification passes → runs P4 (`similarity/pairs`) to filter near-duplicates across the batch or against previously accepted items → handles any shortfall or regeneration policy locally in client code.

---

## 2. Limits & Defaults

Deployment-configurable limits are enforced in application validation (not baked into static OpenAPI bounds). Requests exceeding any limit are **rejected (`422`) and never truncated**.

### 2.1 P1: Retrieve Chunks (`POST /v1/namespaces/{namespace}/retrievals`)

- **Frozen namespaces:** **Allowed** (read-only).
- **Strategies (`strategy`, default `"auto"`):**
  - `"auto"`: uses `full_scope` if all served chunks in scope fit `token_budget`, otherwise `coverage`.
  - `"full_scope"`: returns all served chunks in scope or fails with `422 validation_error` (`data.reason: "scope_too_large"`).
  - `"coverage"`: distributes `token_budget` across top-level `path_keys` groups, rotating away from `recent_topic_ids`.
  - `"targeted"`: retrieves chunks for `topic_ids` (unknown, out-of-allow-list, or orphaned IDs are dropped and reported in `metadata.dropped_topic_ids`; if all are dropped, fails `422` with `data.reason: "no_usable_topics"`).
  - *Forward compatibility:* `strategy` is extensible; tolerate new `strategy_used` values in future versions.

| Parameter | Default / Rule | Limit / Env Override |
|---|---|---|
| `collection_keys` | Required, non-empty | Max `20` (`QUMIND_RETRIEVAL__MAX_COLLECTION_KEYS`) |
| `path_prefix` | `[]` (applies to every listed collection) | Max `32` keys |
| `topic_ids` | `[]` (required for `targeted`, forbidden otherwise; empty list counts as absent) | `1..100` UUIDs |
| `recent_topic_ids` | `[]` (`auto` and `coverage` only; empty list counts as absent) | Max `200` UUIDs |
| `token_budget` | Omitted/`null` → configured maximum | `1..32000` (`QUMIND_RETRIEVAL__MAX_TOKENS`); applied value returned in `metadata.budget_tokens` |
| `max_groups` | `null` (`auto` and `coverage` only) | `>= 1` |
| `include_text` | `false` | When `false`, `text` is **omitted** from each chunk (never `null`) |

### 2.2 P2: Grounded Structured Generation (`pipeline: "grounded_generation"`)

- **Frozen namespaces:** **Rejected** (`409 namespace_frozen`).
- **Prevalidation order:** Qumind checks limits in deterministic order and reports the **first** failure only (`422 invalid_job_input`):
  1. Counts and keys (`too_many_tasks`, `too_many_collection_keys`, then per task in input order: `duplicate_task_key`, `too_many_chunks` after deduplicating chunk IDs within the task, per-task `count_too_large`, then per-job `count_too_large`).
  2. Client `schema` (`schema_not_allowed`).
  3. Each task's `instruction` (`instruction_invalid`).
  4. Collection keys (`collection_keys_empty`, `collection_keys_not_found`).
  5. Chunk read across all tasks without a path prefix (`chunk_not_found`).
  6. Stored source token total per task (`context_too_large`).

| Setting | Default | Env Override | Notes |
|---|---|---|---|
| Tasks per job | `25` | `QUMIND_GROUNDED_GENERATION_MAX_TASKS` | `task_key` (`1..255` chars) must be unique within the job |
| Distinct `chunk_ids` per task | `40` | `QUMIND_GROUNDED_GENERATION_MAX_CHUNKS_PER_TASK` | Duplicate UUIDs in a task are deduplicated preserving order before counting |
| `count` per task | `20` | `QUMIND_GROUNDED_GENERATION_MAX_COUNT_PER_TASK` | `>= 1` |
| Total `count` per job | `100` | `QUMIND_GROUNDED_GENERATION_MAX_TOTAL_COUNT` | Sum of `task.count` across all tasks |
| `collection_keys` per job | `20` | `QUMIND_GROUNDED_GENERATION_MAX_COLLECTION_KEYS` | `>= 1` |
| Instruction + schema prompt text | `4000` chars | `QUMIND_GROUNDED_GENERATION_MAX_INSTRUCTION_CHARS` | Shared budget: `len(normalized_instruction) <= max_instruction_chars - schema_prompt_chars` |
| Source tokens per task | `16000` (`14400` effective) | `QUMIND_GROUNDED_GENERATION_MAX_CONTEXT_TOKENS`, `_CONTEXT_SAFETY_MARGIN_PERCENT` (`10`) | Stored chunk `token_count` sum must fit `max_context_tokens * (100 - margin) // 100` |
| Output tokens per result | `400` (+ `64` envelope) | `QUMIND_GROUNDED_GENERATION_MAX_OUTPUT_TOKENS_PER_RESULT` | Generator `max_tokens = per_result * count + 64` |
| Concurrency & verifier budget | `2` tasks × `4` items; `512` tokens | `_TASK_CONCURRENCY`, `_VERIFICATION_CONCURRENCY`, `_VERIFIER_MAX_OUTPUT_TOKENS` | Up to 8 concurrent verifier calls per job (capped by gateway role cap) |

#### Client `schema` Subset & Limits

`input.schema` describes **one** generated result (`data`). Qumind places it inside its own envelope `{items: [{data, cited_source_ids}]}` so a client schema can never remove citations.

- **Root:** must be `{"type": "object"}`.
- **Node `type`:** every schema node must specify **exactly one** `type` from `object`, `array`, `string`, `integer`, `number`, `boolean` (type arrays and `null` are rejected).
- **Allowed keywords:**
  - Common (all nodes): `type`, `title`, `description`.
  - `object`: `properties` (property names must match `^[A-Za-z][A-Za-z0-9_]{0,63}$`), `required` (must reference declared `properties`, no duplicates), `additionalProperties` (`false` only; Qumind automatically adds `additionalProperties: false` to every object).
  - `array`: `items` (**required**), `minItems`, `maxItems`.
  - `string`: `minLength`, `maxLength`, `enum`, `const`.
  - `integer` / `number`: `minimum`, `maximum` (finite numbers), `enum`, `const`.
  - `boolean`: `const`.
- **Forbidden keywords:** `$ref`, `$defs`, `definitions`, `$schema`, `$id`, `pattern`, `patternProperties`, `format`, `anyOf`, `oneOf`, `allOf`, `not`, `if`/`then`/`else`, `additionalProperties` other than `false`, `default`, `examples`, `exclusiveMinimum`, `exclusiveMaximum`, `multipleOf`, `uniqueItems`, `nullable`, and any unknown keyword.
- **Configurable schema limits** (if an operator overrides any `QUMIND_GROUNDED_GENERATION_MAX_SCHEMA_*` variable, that deployment documents its custom values to clients):

| Limit | Default | Env Override |
|---|---|---|
| Serialized schema size | `16384` bytes (16 KiB) | `QUMIND_GROUNDED_GENERATION_MAX_SCHEMA_BYTES` |
| Nesting depth (root = 1) | `5` | `QUMIND_GROUNDED_GENERATION_MAX_SCHEMA_DEPTH` |
| Total schema nodes | `200` | `QUMIND_GROUNDED_GENERATION_MAX_SCHEMA_NODES` |
| `enum` values per node | `50` | `QUMIND_GROUNDED_GENERATION_MAX_SCHEMA_ENUM_VALUES` |
| `maxLength` | `4000` | `QUMIND_GROUNDED_GENERATION_MAX_SCHEMA_STRING_LENGTH` |
| `maxItems` | `50` | `QUMIND_GROUNDED_GENERATION_MAX_SCHEMA_ARRAY_ITEMS` |
| `description` length | `300` chars | `QUMIND_GROUNDED_GENERATION_MAX_SCHEMA_DESCRIPTION_CHARS` |
| `title` length | `80` chars | `QUMIND_GROUNDED_GENERATION_MAX_SCHEMA_TITLE_CHARS` |

#### Instruction & Prompt-Text Sanitization

- `task.instruction` is Unicode NFC-normalized with `\r\n` and `\r` converted to `\n`.
- Blank/whitespace-only strings or disallowed characters (Unicode `Cc` control characters or `Cs` surrogates, **except** `\n` and `\t`) are rejected with `instruction_invalid` (`data.rule`: `"empty"` or `"invalid_character"`).
- Reserved delimiters (`<source`, `</source`, `<sources`, `</sources`, `<task`, `</task`, including case or invisible-character variants) are **neutralized** rather than rejected, and placed inside a `<task>` block (never in a system prompt).
- Schema `title` and `description` strings have disallowed characters stripped, reserved delimiters neutralized, and their combined cleaned length (`schema_prompt_chars`) counts against each task's `max_instruction_chars` budget.
- Instruction length is measured **before** tag neutralization so client-side length checks match server behavior.

### 2.3 P3: Grounding Verification (`pipeline: "grounding_check"`)

- **Frozen namespaces:** **Rejected** (`409 namespace_frozen`).
- **Claim sanitization:** NFC-normalized with `\n` line endings; blank strings or disallowed control/surrogate characters (other than `\n`, `\t`) fail with `claim_invalid` (`data.rule`: `"empty"` or `"invalid_character"`). Length is checked before delimiter neutralization.

| Setting | Default | Env Override | Notes |
|---|---|---|---|
| Items per job | `50` | `QUMIND_GROUNDING_CHECK_MAX_ITEMS` | `item_key` (`1..255` chars) must be unique within the job |
| Claim length | `2000` chars | `QUMIND_GROUNDING_CHECK_MAX_CLAIM_CHARS` | Measured after NFC normalization |
| Distinct `chunk_ids` per item | `20` | `QUMIND_GROUNDING_CHECK_MAX_CHUNKS_PER_ITEM` | Duplicate UUIDs deduplicated preserving order |
| `collection_keys` per job | `20` | `QUMIND_GROUNDING_CHECK_MAX_COLLECTION_KEYS` | `>= 1` |
| Source tokens per item | `16000` | `QUMIND_GROUNDING_CHECK_MAX_SOURCE_TOKENS_PER_ITEM` | Sum of stored chunk `token_count` (no safety margin) |
| Output tokens / concurrency | `512` tokens; `4` items | `_MAX_OUTPUT_TOKENS`, `_ITEM_CONCURRENCY` | Verifier `reason` is capped at `300` chars and sanitized |

### 2.4 P4: Similarity Pairs (`POST /v1/namespaces/{namespace}/similarity/pairs`)

- **Frozen namespaces:** **Rejected** (`409 namespace_frozen`).
- **Privacy & storage:** Reads no stored documents or collections; input `texts` and `against` are neither stored nor logged. Records `usage_event` with `source = request` (except for single-text self-comparison, which returns `pairs: []` with no embedder call).
- **Pairing semantics:**
  - When `against` is omitted or `null`: compares `texts` against itself (`0 <= a < b < len(texts)`).
  - When `against` is provided (must have `>= 1` item): compares cross-set pairs `(a, b)` where `a` indexes `texts` and `b` indexes `against`.
  - Results are sorted by `score` descending, tie-broken by `a` ascending, then `b` ascending, and truncated to `max_pairs`.

| Parameter / Limit | Default | Env Override | Notes |
|---|---|---|---|
| `texts` count | `1..200` | `QUMIND_SIMILARITY__MAX_TEXTS` | Applied independently to `texts` and `against` |
| Characters per text | `<= 2000` | `QUMIND_SIMILARITY__MAX_TEXT_CHARS` | Applied independently to each item in `texts` and `against` |
| Total characters per list | `<= 100000` | `QUMIND_SIMILARITY__MAX_TOTAL_CHARS` | Applied independently to `texts` and `against` |
| `min_score` | **Required** (`0.0..1.0`) | — | Finite float; no server default |
| `max_pairs` | Default `200`, max `1000` | `QUMIND_SIMILARITY__MAX_PAIRS` | If a deployment lowers `MAX_PAIRS` below `200`, pass `max_pairs` explicitly within that limit |

---

## 3. Error Codes, HTTP Statuses & Rejection Reasons

Every HTTP error uses the standard envelope:

```json
{
  "code": "snake_case_code",
  "message": "Client-safe human-readable message",
  "system_message": "Present only when QUMIND_ENV != production",
  "data": { "reason": "..." },
  "server_time": "2026-11-20T10:00:00Z"
}
```

### 3.1 HTTP Error Responses

| HTTP | `code` | When / Headers / `data.reason` |
|---|---|---|
| `400` | `malformed_request` | Unparseable JSON or malformed multipart body. |
| `401` | `invalid_api_key` | Missing, malformed, or revoked Bearer key (`WWW-Authenticate: Bearer`). |
| `404` | `namespace_not_found` | Missing namespace, another client app's namespace, or namespace currently purging. |
| `404` | `job_not_found`, `unknown_pipeline` | Missing/other-namespace job (`GET /jobs/{id}`) or unknown pipeline name (`POST /jobs`). |
| `409` | `namespace_frozen` | Submitting a job or calling `similarity/pairs` on a frozen namespace. |
| `409` | `namespace_purging` | `PUT /v1/namespaces/{namespace}` while an earlier namespace with that key is purging (collections/documents under a purging namespace return `404 namespace_not_found`). |
| `409` | `idempotency_key_conflict` | Reusing an `idempotency_key` with a different request body/pipeline or in another namespace. |
| `409` | `content_not_ready` | `POST /retrievals` when no document in the listed collections is indexed yet (wins over `no_usable_topics`). |
| `413` | `payload_too_large`, `document_too_large` | Request body or inline document exceeds server size limits. |
| `415` | `unsupported_media_type` | Unsupported `Content-Type`. |
| `422` | `validation_error` | Sync routes (`retrievals`, `similarity/pairs`) or malformed job envelope/path. Always carries `data.reason` (see below). |
| `422` | `invalid_job_input` | Job submission `input` schema or `prevalidate` failure. Always carries `data.reason` (see below). |
| `429` | `rate_limited` | Per-client-app rate limit exceeded across `/v1`; wait `Retry-After` seconds (`data.retry_after_s`). |
| `503` | `model_unavailable` | Sync `similarity/pairs` when `embedder` retries are exhausted; wait `Retry-After` seconds (`5`s). |
| `500` | `internal_error` | Unexpected server failure. |

### 3.2 `422` `data.reason` Reference

**`validation_error` (`POST /retrievals`, `POST /similarity/pairs`, malformed job envelope/path):**
- `input_schema_invalid`: body, path, or query field failed schema validation (`data.errors` lists `{loc, type, message}` without echoing submitted values).
- *Retrieval:* `collection_keys_not_found` (`data.collection_keys`), `scope_too_large` (`data.total_tokens`, `data.budget_tokens`), `no_usable_topics`, `token_budget_too_large` (`data.max_token_budget`), `too_many_collection_keys` (`data.max_collection_keys`), `topic_ids_required`, `field_not_allowed` (`data.fields`).
- *Similarity:* `too_many_texts` (`field`, `count`, `max_texts`), `text_too_long` (`field`, `index`, `length`, `max_text_chars`), `total_too_large` (`field`, `total_chars`, `max_total_chars`), `max_pairs_too_large` (`requested`, `max_pairs`).

**`invalid_job_input` (`POST /jobs`):**
- *Shared:* `input_schema_invalid` (`data.errors` relative to `input`), `collection_keys_empty` (`collection_keys: []`), `collection_keys_not_found` (`collection_keys`), `no_usable_topics`.
- *`grounded_generation`:* `too_many_tasks` (`max_tasks`), `too_many_collection_keys` (`max_collection_keys`), `duplicate_task_key` (`task_key`), `too_many_chunks` (`task_key`, `max_chunks_per_task`), `count_too_large` (`task_key` + `max_count_per_task`, or `total_count` + `max_total_count`), `schema_not_allowed` (`path`, `rule`), `instruction_invalid` (`rule`, `task_key`, plus `max_instruction_chars` and `schema_prompt_chars` when `rule: "too_long"`), `chunk_not_found` (`chunk_ids`), `context_too_large` (`task_key`, `tokens`, `budget_tokens`).
- *`grounding_check`:* `too_many_items` (`max_items`), `too_many_collection_keys` (`max_collection_keys`), `duplicate_item_key` (`item_key`), `too_many_chunks` (`item_key`, `max_chunks_per_item`), `claim_too_long` (`rule: "too_long"`, `item_key`, `max_claim_chars`), `claim_invalid` (`rule: "empty" | "invalid_character"`, `item_key`), `chunk_not_found` (`chunk_ids`), `context_too_large` (`item_key`, `tokens`, `max_source_tokens_per_item`).

*Note:* New `data.reason` values may be added in future non-breaking updates; clients should handle unknown reasons gracefully.

### 3.3 Async Job Failure Codes (`status == "failed"`)

When a job finishes with `status: "failed"`, `error` is `{code, message, data?}`:

| `error.code` | Cause & Retry Guidance |
|---|---|
| `chunks_unavailable` | One or more `collection_keys` were deleted or `chunk_ids` became stale before execution (detected before any model call). Re-retrieve fresh `chunk_ids` and submit a new job with a new `idempotency_key`. |
| `model_unavailable` | Transient model-server failure persisted across all job retry attempts (up to 3 attempts). Safe to retry later with a new `idempotency_key` if desired. |
| `structured_output_invalid` | Generator or verifier returned invalid structured output even after 2 repair retries (`data: {role, attempts}`). Whole job fails immediately without job-level retry; `usage` still reports all model calls made. |
| `content_not_ready` | Named collections have no indexed content at run time. |
| `invalid_job_input` | Run-time revalidation failed (e.g., deployment limits tightened or targeted topics became unusable). |
| `job_timeout` | Attempt exceeded `QUMIND_JOB_TIMEOUT_S`. |
| `attempts_exhausted` | Attempt limit reached after worker crash/lease recovery. |
| `internal_error` | Unexpected worker failure. |

### 3.4 `grounded_generation` Item-Level `RejectionReason` (5 Locked Values)

A `grounded_generation` job can succeed with `returned < requested` when individual generated items fail screening. Failed items are omitted from `results` and recorded in `rejected` with `{index, reason}`:

| `reason` | Meaning |
|---|---|
| `schema_invalid` | Item did not match `{data, cited_source_ids}` or `data` failed validation against your `schema`. |
| `uncited` | Model returned an empty `cited_source_ids` list. |
| `citation_outside_context` | Item cited any label outside its task's shown sources `S1..Sn` — **including mixed citations** that combine valid labels with an unknown label (unknown labels are never silently stripped). |
| `unsupported` | Inline `verifier` judged the cited chunks **contradict** the item's `data`. |
| `insufficient` | Inline `verifier` judged the cited chunks **insufficient** to entail the item's `data`. |

---

## 4. Stale Chunk IDs & Recovery

A `chunk_id` is valid **only** while its document's served version (`chunk.content_hash = document.indexed_content_hash`) and active `embedding_model` remain current:

- **During re-indexing (`PUT .../documents/{doc}`):** Qumind continues serving the *previous* version's chunk IDs until the new version swaps in atomically. Once the swap commits, old chunk IDs immediately cease to resolve.
- **During `POST /retrievals`:** If a re-index swap invalidates chunks mid-request, Qumind retries the retrieval once and drops any chunks that are still missing.
- **At job submission (`POST /jobs`):** Stale, deleted, wrong-model, foreign-namespace, and out-of-allow-list chunk IDs all fail identically with `422 invalid_job_input` (`data.reason: "chunk_not_found"`, listing only IDs you sent).
- **Between submission and execution:** If a document is re-indexed or deleted after `POST /jobs` accepted the job, `run` re-checks all chunks **before any model call** and fails the job with `error.code = "chunks_unavailable"`.

**Recovery pattern:**
1. Catch `chunk_not_found` (at `POST /jobs`) or `chunks_unavailable` (from `GET /jobs/{id}` / webhook).
2. Re-call `POST /v1/namespaces/{namespace}/retrievals` to obtain current `chunk_id`s.
3. Submit a **new** job with the fresh `chunk_id`s and a **new** `idempotency_key` (reusing the old `idempotency_key` with updated `chunk_ids` will return `409 idempotency_key_conflict`).

---

## 5. Similarity Threshold Calibration per Embedding Model

Qumind requires `min_score` in `[0.0, 1.0]` and intentionally provides **no default threshold**:

- Cosine similarity distributions vary substantially across embedding models and languages. A threshold such as `0.85` on one model may catch near-duplicates cleanly, while on another model unrelated domain sentences may already score `0.82`.
- Every `similarity/pairs` (and `retrievals`) response includes `embedding_model`.
- **Client best practices:**
  1. Persist your calibrated `min_score` **keyed by `embedding_model`** and language.
  2. Calibrate using a small labeled set of true duplicates vs. distinct items from your own domain.
  3. Inspect `response.embedding_model`; if it changes (operator upgraded the active embedder), trigger recalibration rather than silently applying the old threshold.
  4. Use `against` when checking newly generated items against an existing accepted pool so you only score `new × existing` rather than re-scoring `existing × existing`.

---

## 6. Job Idempotency, Terminal States & Webhooks

### 6.1 Idempotent Job Submission

- `idempotency_key` (`1..255` chars) is unique across **all namespaces of your client app**.
- Repeating the **exact same** `(namespace, pipeline, input)` with the same `idempotency_key` returns `200 OK` with `{job_id, status}` for the original job and queues nothing.
- Reusing the same `idempotency_key` with a different `pipeline` or `input`, or in a **different namespace**, returns `409 idempotency_key_conflict`.
- **Tip:** Prefix keys with `{namespace}:` or use per-attempt UUIDs when retrying after fixing `chunk_ids` or limits.

### 6.2 Terminal States & Purge Behavior

- Public job statuses are `"queued"`, `"running"`, `"succeeded"`, and `"failed"`.
- **Frozen namespaces:** Jobs already `queued` or `running` when a namespace is frozen finish normally and still deliver webhooks.
- **Purged namespaces (`DELETE /v1/namespaces/{namespace}`):** Queued and running jobs are cancelled internally; **no webhook is sent** for cancelled jobs, and subsequent `GET` requests return `404 namespace_not_found`.

### 6.3 Webhook Delivery, Deduplication & HMAC Verification

When a job reaches `"succeeded"` or `"failed"` and your client app has a configured webhook URL (HTTPS and public IP only in all environments), Qumind delivers `WebhookPayloadV1` **at least once** with exponential backoff retries:

```json
{
  "event": "job.completed",
  "version": 1,
  "delivery_id": "3f1c9b52-0d3e-4a57-9a53-8f1d0a0b6c11",
  "job_id": "7d4e2a10-5b6c-4f3a-8d2e-1c9b0a7e4f22",
  "namespace": "acme-ops",
  "pipeline": "grounded_generation",
  "status": "succeeded",
  "output": { "...": "..." },
  "error": null,
  "usage": { "model_calls": 2, "input_tokens": 1200, "output_tokens": 340, "...": "..." },
  "occurred_at": "2026-11-20T10:01:12Z"
}
```

- **Deduplication:** Retries reuse the same `delivery_id`. Make your webhook handler idempotent by deduplicating on `delivery_id` (and/or `job_id` for terminal-state processing). Always keep `GET /v1/namespaces/{namespace}/jobs/{job_id}` polling as a fallback.
- **Signature verification:** Qumind signs the raw request body using HMAC-SHA256 over `<timestamp>.<body>`:
  - `X-Qumind-Timestamp`: Unix epoch seconds (integer string)
  - `X-Qumind-Signature`: `sha256=<hex>`

Reference Python verification (rejecting timestamps older or newer than 5 minutes):

```python
import hashlib
import hmac
import time


def verify_qumind_webhook(
    secret: str,
    timestamp_header: str,
    signature_header: str,
    raw_body: bytes,
    *,
    tolerance_s: int = 300,
) -> None:
    if not signature_header.startswith("sha256="):
        raise ValueError("Invalid signature prefix")
    sent_at = int(timestamp_header)
    if abs(time.time() - sent_at) > tolerance_s:
        raise ValueError("Webhook timestamp outside tolerance")
    message = timestamp_header.encode() + b"." + raw_body
    expected = "sha256=" + hmac.new(secret.encode(), message, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected.encode(), signature_header.encode()):
        raise ValueError("Webhook signature mismatch")
```

---

## 7. Guarantees & Important Caveats

### 7.1 What Qumind Guarantees

- **Isolation & allow-list enforcement:** Queries filter by `namespace_id` (backed by Postgres RLS) and your explicit `collection_keys` allow-list before ranking or chunk reads.
- **Prompt ownership & delimiter safety:** Qumind owns all system prompts. Client `instruction`, `schema` prompt text, `claim`, and chunk texts are treated as untrusted data inside neutralized delimiters.
- **Schema & citation gating:** Every returned `grounded_generation` item conforms to your normalized `schema`, cites ≥1 chunk from its task's `chunk_ids` (mixed citations rejected), and carries DB-derived `topic_ids` and `document_keys`.
- **Grounding verification:** When `verification: "required"`, every returned item passed `core/grounding` verification (`grounding.status: "supported"`); when `verification: "none"`, items carry `grounding.status: "unverified"`.
- **Deterministic ordering & complete usage metering:** `tasks`, `results`, `rejected` (sorted by `index`), and `similarity` pairs (`(-score, a, b)`) are deterministically ordered. `usage` reports all attempts, including failed calls.

### 7.2 What Qumind Does Not Guarantee

- **Domain/product correctness or batch completeness:** Qumind enforces your JSON schema and grounding against sources, not domain-specific invariants (e.g., business rules that cannot be expressed in the JSON Schema subset) or shortfall thresholds (`returned < requested` is normal and never retried/regenerated by Qumind).
- **Prompt pinning:** `prompt_version` is reported in output (`"grounded_generation.v1"`, `"grounding_check.v1"`), but clients cannot pin older prompt versions.
- **Untrusted verifier `reason`:** `grounding_check`'s `reason` is sanitized model prose (`<= 300` chars) for human review/logging; never branch business logic on its text.

### 7.3 Key Design Caveats & Workarounds (D42)

1. **One-claim inline verification (per-field workaround):**
   Inline verification (`verification: "required"`) serializes each item's entire `data` object (sorted-key JSON) and verifies it as a **single claim** (`verification_fields` is not part of `/v1` yet). For complex multi-field objects where one weak field could reject the whole item or you need per-field verdicts, run `grounded_generation` with `verification: "none"` (receiving `grounding.status: "unverified"`), then submit a `grounding_check` job with one item per field against that result's `source_chunk_ids`.
2. **`document_keys` multi-collection ambiguity:**
   A `document_key` is unique per collection, not across collections. If a job's `collection_keys` spans multiple collections that share a `document_key` (e.g. `"spec-overview"` in both `"v1-manual"` and `"v2-manual"`), `result.document_keys` returns deduplicated document keys without collection keys. Correlate via `result.source_chunk_ids` against the chunk metadata returned by `POST /retrievals` whenever disambiguation across collections is required.
3. **Self-check caveat (`model_role: "verifier"` + `verification: "required"`):**
   Setting `model_role: "verifier"` alongside `verification: "required"` causes the **same** configured model to both generate and verify the output, weakening verifier independence. Prefer `model_role: "generator"` with `verification: "required"` (when distinct models serve `generator` and `verifier`), or use `model_role: "verifier"` with `verification: "none"` for single-pass evaluation/extraction tasks.

---

## 8. Complete Worked Example (Product-Neutral)

Scenario: A client application maintains technical equipment manuals in namespace `"acme-ops"`, collection `"safety-manuals"`, and wants to synthesize verified **safety reference notes** (`title`, `hazard_level`, `procedure`), verify an individual procedure step separately, and deduplicate against existing notes.

### Step 1: Retrieve Chunks (`P1`)

```http
POST /v1/namespaces/acme-ops/retrievals HTTP/1.1
Authorization: Bearer qm_live_...
Content-Type: application/json

{
  "collection_keys": ["safety-manuals"],
  "strategy": "auto",
  "path_prefix": ["thermal-units"],
  "token_budget": 8000,
  "include_text": false
}
```

Response `200 OK`:

```json
{
  "strategy_used": "full_scope",
  "embedding_model": "embedder-v1",
  "chunks": [
    {
      "chunk_id": "9d1f0c52-3c54-4f0e-8f4a-0a8a0e3c1b21",
      "collection_key": "safety-manuals",
      "document_key": "kiln-ops-guide",
      "ordinal": 2,
      "heading_trail": ["Thermal Units", "Cool-Down"],
      "path_keys": ["thermal-units", "cool-down"],
      "token_count": 380,
      "topic_ids": ["5b1c0a0e-6d0f-4a9b-9a53-0c7d6a2f3e11"]
    },
    {
      "chunk_id": "2c8a4e10-7b12-4d39-91f2-6b4e9d0a5c33",
      "collection_key": "safety-manuals",
      "document_key": "kiln-ops-guide",
      "ordinal": 3,
      "heading_trail": ["Thermal Units", "Lockout"],
      "path_keys": ["thermal-units", "lockout"],
      "token_count": 410,
      "topic_ids": ["5b1c0a0e-6d0f-4a9b-9a53-0c7d6a2f3e11"]
    }
  ],
  "metadata": {
    "dropped_topic_ids": [],
    "uncovered_group_keys": [],
    "total_tokens": 790,
    "budget_tokens": 8000
  }
}
```

### Step 2: Submit Grounded Generation Job (`P2`)

```http
POST /v1/namespaces/acme-ops/jobs HTTP/1.1
Authorization: Bearer qm_live_...
Content-Type: application/json

{
  "pipeline": "grounded_generation",
  "idempotency_key": "acme-ops:batch-20261120-01:generate",
  "input": {
    "collection_keys": ["safety-manuals"],
    "schema": {
      "type": "object",
      "title": "SafetyReferenceNote",
      "properties": {
        "title": { "type": "string", "minLength": 5, "maxLength": 120 },
        "hazard_level": { "type": "string", "enum": ["low", "medium", "high"] },
        "procedure": { "type": "string", "minLength": 10, "maxLength": 600 }
      },
      "required": ["title", "hazard_level", "procedure"]
    },
    "tasks": [
      {
        "task_key": "cool-down-notes",
        "instruction": "Extract concise operator safety reference notes strictly supported by the manual excerpts.",
        "chunk_ids": [
          "9d1f0c52-3c54-4f0e-8f4a-0a8a0e3c1b21",
          "2c8a4e10-7b12-4d39-91f2-6b4e9d0a5c33"
        ],
        "count": 2
      }
    ],
    "model_role": "generator",
    "verification": "required"
  }
}
```

Response `202 Accepted` (or `200 OK` on identical retry):

```json
{
  "job_id": "7d4e2a10-5b6c-4f3a-8d2e-1c9b0a7e4f22",
  "status": "queued"
}
```

### Step 3: Receive Webhook or Poll `GET /jobs/{job_id}`

`GET /v1/namespaces/acme-ops/jobs/7d4e2a10-5b6c-4f3a-8d2e-1c9b0a7e4f22` (`200 OK`):

```json
{
  "job_id": "7d4e2a10-5b6c-4f3a-8d2e-1c9b0a7e4f22",
  "pipeline": "grounded_generation",
  "status": "succeeded",
  "output": {
    "prompt_version": "grounded_generation.v1",
    "tasks": [
      {
        "task_key": "cool-down-notes",
        "requested": 2,
        "returned": 1,
        "results": [
          {
            "data": {
              "title": "Verify Thermal Isolation Before Opening Chamber",
              "hazard_level": "high",
              "procedure": "Confirm chamber temperature is below 45 C and apply lockout tag before unsealing the access hatch."
            },
            "source_chunk_ids": [
              "9d1f0c52-3c54-4f0e-8f4a-0a8a0e3c1b21",
              "2c8a4e10-7b12-4d39-91f2-6b4e9d0a5c33"
            ],
            "topic_ids": ["5b1c0a0e-6d0f-4a9b-9a53-0c7d6a2f3e11"],
            "document_keys": ["kiln-ops-guide"],
            "grounding": { "status": "supported" }
          }
        ],
        "rejected": [
          { "index": 1, "reason": "insufficient" }
        ]
      }
    ]
  },
  "error": null,
  "attempts": 1,
  "created_at": "2026-11-20T10:00:00Z",
  "started_at": "2026-11-20T10:00:01Z",
  "finished_at": "2026-11-20T10:00:09Z",
  "usage": {
    "model_calls": 3,
    "input_tokens": 1850,
    "output_tokens": 410,
    "estimated_input_tokens": 0,
    "duration_ms": 7400,
    "cost_micros_by_currency": { "USD": 950 },
    "by_attempt": [
      {
        "job_attempt": 1,
        "model_calls": 3,
        "input_tokens": 1850,
        "output_tokens": 410,
        "estimated_input_tokens": 0,
        "duration_ms": 7400,
        "cost_micros_by_currency": { "USD": 950 }
      }
    ],
    "by_role": [
      {
        "role": "generator",
        "currency": "USD",
        "model_calls": 1,
        "input_tokens": 920,
        "output_tokens": 230,
        "estimated_input_tokens": 0,
        "duration_ms": 4100,
        "cost_micros": 600,
        "outcome_counts": { "succeeded": 1 }
      },
      {
        "role": "verifier",
        "currency": "USD",
        "model_calls": 2,
        "input_tokens": 930,
        "output_tokens": 180,
        "estimated_input_tokens": 0,
        "duration_ms": 3300,
        "cost_micros": 350,
        "outcome_counts": { "succeeded": 2 }
      }
    ]
  }
}
```

### Step 4: Per-Field / Standalone Claim Verification (`P3`, Optional)

If you generated with `verification: "none"` (or want an independent verdict on a single field):

```http
POST /v1/namespaces/acme-ops/jobs HTTP/1.1
Authorization: Bearer qm_live_...
Content-Type: application/json

{
  "pipeline": "grounding_check",
  "idempotency_key": "acme-ops:batch-20261120-01:verify-fields",
  "input": {
    "collection_keys": ["safety-manuals"],
    "items": [
      {
        "item_key": "note-0-procedure",
        "claim": "Confirm chamber temperature is below 45 C and apply lockout tag before unsealing the access hatch.",
        "chunk_ids": [
          "9d1f0c52-3c54-4f0e-8f4a-0a8a0e3c1b21",
          "2c8a4e10-7b12-4d39-91f2-6b4e9d0a5c33"
        ]
      }
    ]
  }
}
```

Job `output` once `"succeeded"`:

```json
{
  "prompt_version": "grounding_check.v1",
  "items": [
    {
      "item_key": "note-0-procedure",
      "verdict": "supported",
      "reason": "The cited passages specify waiting until chamber temperature drops below 45 C and applying a lockout tag prior to unsealing.",
      "relied_on_chunk_ids": [
        "9d1f0c52-3c54-4f0e-8f4a-0a8a0e3c1b21",
        "2c8a4e10-7b12-4d39-91f2-6b4e9d0a5c33"
      ]
    }
  ]
}
```

### Step 5: Deduplicate New Notes Against Existing Notes (`P4`)

```http
POST /v1/namespaces/acme-ops/similarity/pairs HTTP/1.1
Authorization: Bearer qm_live_...
Content-Type: application/json

{
  "texts": [
    "Verify Thermal Isolation Before Opening Chamber: Confirm chamber temperature is below 45 C and apply lockout tag before unsealing the access hatch."
  ],
  "against": [
    "Check that the kiln chamber has cooled under 45 C and lock out power prior to opening the hatch.",
    "Inspect exhaust manifold gaskets every 500 operating hours."
  ],
  "min_score": 0.88,
  "max_pairs": 200
}
```

Response `200 OK`:

```json
{
  "embedding_model": "embedder-v1",
  "pairs": [
    {
      "a": 0,
      "b": 0,
      "score": 0.92
    }
  ]
}
```

Because `(a=0, b=0)` met `min_score: 0.88`, the client drops new note `0` as a near-duplicate of existing note `0`, or decides locally whether to run another generation round for the remaining shortfall.

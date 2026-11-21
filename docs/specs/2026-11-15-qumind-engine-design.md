# Qumind Engine — Design Specification

> Status: **Draft v1 (unreleased)**, architecture planning only; nothing built yet. Amendments A1–A14 and owner decisions D10–D24 applied 2026-11-15 (see *Amendments applied* at the end). Architect decisions D25–D27 (M1.4 content source and upsert semantics) added 2026-11-16, **confirmed by owner 2026-11-16**. Architect decision D28 (indexing enqueue dedup, P1-27 review) added 2026-11-16, **confirmed by owner 2026-11-16**. Architect decisions D29–D30 (fetch sources and the egress guard, P1-30 design) added 2026-11-16, **confirmed by owner 2026-11-16** (plan O15–O21). **2026-11-19: owner approved option B** (plan O25–O37 at the architect's defaults): the `assessment` pipeline is not built in Qumind; its logic lives in the client app, and Qumind exposes generic building blocks. Recorded as D33–D37 (D32 is reserved for the pending purge-mechanics text, plan O24); §6.8 and §8 replaced; A11 superseded. Draft and rationale: `docs/specs/2026-11-19-option-b-primitives.md`. **2026-11-19 (P2B-02 review):** owner approved the architect's amendments A-R1 to A-R6 and the job-path reasons item, recorded as D38 (plan O42) in §6.6, §6.7, §6.8, and §6.12. **2026-11-19 (P2B-04 review):** owner approved the architect's `grounding_check` contract details as D39 (plan O43, §6.8, §7) and pipeline-declared model roles with a startup check as D40 (plan O44, §6.7, §7). **2026-11-19 (P2B-05 review):** owner approved the `grounded_generation` contract details as D41 (plan O45, O46, §6.8), with configurable client schema limits. **2026-11-19 (P2B-06 review):** owner finalized the `grounded_generation` run and verification contract details as D42 (plan O47, §6.8, §7): mixed citations reject the item as `citation_outside_context`, verifier `unsupported` and `insufficient` verdicts split into separate rejection reasons, and the `document_keys` multi-collection and single-claim verification caveats are documented.
> Scope: the **Qumind** engine only. How a specific product integrates with Qumind is documented in that product's own repository.

---

## 1. Intent & Why

Many products need the same AI building blocks: take a body of documents, understand what's in it, find the right parts, and generate something structured and trustworthy from them (answers, summaries, extracted fields, checked content).

**Qumind** is a general-purpose, **self-hosted** AI engine that provides these blocks behind one versioned HTTP API. Products ("client apps") push their documents in and use generic **building blocks** (retrieval, grounded generation, grounding verification, similarity) and **pipelines** as asynchronous jobs. Qumind knows nothing about any client's domain; each client maps its own data to Qumind's generic model.

The first building blocks (D33) are **retrieval** over a collection (with even coverage, a slice, or focused on topics), **grounded structured generation** (output that cites the chunks it came from, in a shape the client defines), **grounding verification** (do these chunks support this claim), and **similarity scoring** (for duplicate detection). Product-specific logic, such as turning those blocks into practice questions, belongs to the client app. Further pipelines (`doc_qa`, `summarize`, `extract`) reuse the same core.

**Names:** brand **Qumind** ("mind" = knowledge). GitHub repo `AzzBAN/qumind` (owner's personal account), PyPI distribution `qumind-ai`, Python import `qumind`. (`qumind` on PyPI and the `qumind` GitHub user are taken.)

---

## 2. Goals, Non-Goals, Anti-Goals

### Goals (v1)
1. A generic core: client apps, isolated namespaces, document ingestion (markdown, text, PDF), chunking, embeddings, a **topic index**, retrieval strategies, a local-model gateway, async jobs, signed webhooks, and usage metering.
2. **Coverage-aware retrieval**: generate from a collection too large for one prompt while representing every part of it evenly.
3. **Topic-targeted retrieval**: given topic IDs, find all content that teaches those topics.
4. **Grounded structured generation and grounding verification** as generic building blocks: output that cites its sources, is validated by Qumind, and can be checked against those sources, so a client can build trustworthy content without human review of every item (D33, D35, D37).
5. Everything runs on **local, self-hosted models**.
6. A local CLI harness, so the engine can be developed and evaluated with no client app.

### Non-Goals (v1)
- Product-specific pipelines (for example question generation). The client composes the building blocks (D33). Pipelines such as `doc_qa`, `summarize`, and `extract` are designed for, not built.
- AI grading of open-ended answers.
- Storing end-user data (scores, attempts, user identities). That stays with the client; Qumind receives only topic IDs.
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
| D11 | **Retention:** job `input`/`output`, usage events, webhook deliveries, and original files are kept until namespace purge. No time-based expiry (TTL) in Phase 1 (§6.13). For files, "kept" means originals are not discarded after indexing; deleting their document or collection removes them (D18) | Owner (2026-11-15, plan O5) |
| D12 | **Reported usage** includes every attempt, failed ones too, with a per-attempt breakdown. This is metering, not billing (§6.7) | Owner (2026-11-15, plan O6) |
| D13 | **Cost rates** per model, and the currency, are configuration, not code (§6.3) | Owner (2026-11-15, plan O7) |
| D14 | **Provisioning** of client apps, API keys, and webhook URLs/secrets is **CLI-only** (operator admin CLI). There is no admin API in v1 (§6.10) | Owner (2026-11-15, plan O10) |
| D15 | **Namespace purge is asynchronous:** `DELETE` returns `202`, the namespace returns `404` immediately, and an internal `purging` status (never exposed) blocks re-creation until the purge finishes (§6.13) | Owner (2026-11-15, plan O11) |
| D16 | **Re-index on `PUT`:** a `PUT document` re-queues indexing when `status = failed` or `content_hash != indexed_content_hash`, even if the submitted content is unchanged, and returns the new outcome `reindex_queued` (§6.4) | Owner (2026-11-15, P1-00 follow-up a) |
| D17 | **Purge vs in-flight work:** purge sets `purging` first (404, new work rejected), cancels queued jobs, and running jobs stop at step boundaries. Job writes hold `FOR SHARE` on the namespace row; purge's delete phase takes `FOR UPDATE`, so no job write lands after deletion starts. Purge waits for running jobs to stop, bounded by the job timeout (lease), then deletes. No webhooks for purge-cancelled jobs (§6.13) | Owner (2026-11-15, P1-00 follow-up b) |
| D18 | **Document and collection deletes remove stored files:** after the DB delete commits, an idempotent, outbox-backed worker step deletes the files. Usage rows survive (§6.4, §6.13) | Owner (2026-11-15, P1-00 follow-up c) |
| D19 | **Input-limit status codes:** `413` for oversized request bodies and documents, `422` (`invalid_job_input` on jobs) for value-level limit violations, `400` for malformed requests. Never truncate (§6.4, §6.12) | Owner (2026-11-15, P1-00 follow-up d) |
| D20 | **`usage_event` is a ledger:** `document_id` has no foreign key; a `source` column (`job` \| `indexing`) drives the CHECK; indexing rows keep a `document_key` snapshot; `job_id` and `namespace_id` keep their foreign keys (§6.3) | Owner (2026-11-15, P1-00 follow-up e) |
| D21 | **Replaced files are kept:** when a new file replaces a document's content source, the previous original file is not deleted. Like every original (D11), it is kept until namespace purge, and it is removed earlier only if its document or collection is deleted (D18) (§6.4, §6.13) | Owner (2026-11-15, was open item §9.5) |
| D22 | **`usage_event` indexing rows also snapshot `collection_key`**, alongside `document_key`; the CHECK requires both for `source = indexing` (§6.3) | Owner (2026-11-15, D16–D20 follow-up) |
| D23 | **Pipeline-specific settings live in the pipeline, not in core config.** Limits and tunables that belong to one pipeline sit in that pipeline's own settings class, because core must not carry pipeline vocabulary (§6.8). (The original example, an assessment `max_question_count`, no longer applies: D33.) | Owner (2026-11-15, D16–D20 follow-up) |
| D24 | **`namespace` RLS also admits a namespace context:** the policy is `client_app_id = NULLIF(current_setting('app.client_app_id', true), '')::uuid OR id = NULLIF(current_setting('app.namespace_id', true), '')::uuid`. Workers and sweeper-dispatched items set only `app.namespace_id` and can then see (and fence on) their own namespace row. A namespace context already grants all of that namespace's data, so seeing its own row adds no access; unset settings still fail closed (§6.3, §6.13) | Owner (2026-11-15, D17 write-fence follow-up) |
| D25 | **Inline content is stored as an original:** inline `content` on a `PUT` is written through the file store as a `document_file` row (`origin = inline`, `mime_type` from the optional `content_type`, default `text/markdown`), exactly like an uploaded file. Each content version is an immutable object with a fresh file ID, so indexing reads one path for every source and always gets the bytes that match its expected hash. The document service writes it, inside the fenced transaction, only when the content hash changes; a failure before commit leaves at most one unreferenced object under the document's prefix, which is never read and is removed by the document or collection prefix delete, or purge (§6.3, §6.4, §6.5) | Architect (2026-11-16, M1.4); owner confirmed 2026-11-16 |
| D26 | **Current content source:** `document_file.superseded_at` (`NULL` = current). A partial unique index allows at most one current row per document. Replacing a source sets `superseded_at` on the old row and inserts the new one in the same transaction. No current row means the document has no content yet. `document.content_hash` always equals the current row's `content_hash` once it is stored (§6.3, §6.4) | Architect (2026-11-16, M1.4); owner confirmed 2026-11-16 |
| D27 | **Omitted vs `null` on `PUT`:** an omitted field leaves the stored value unchanged. An explicit `"title": null` clears the title (documents and collections). Explicit `null` for `content`, `path`, or `metadata` is rejected with `422` (send `[]` or `{}` to clear `path` or `metadata`; v1 has no way to remove a content source) (§6.4) | Architect (2026-11-16, M1.4); owner confirmed 2026-11-16 |
| D28 | **Indexing is deduplicated at enqueue; only the swap is serialized.** An index task's queue job ID is deterministic, `index:{document_id}:{content_hash}`, and the queue drops an enqueue whose ID is already queued or running. Repeated `PUT`s, D16 re-queues, and sweeper re-enqueues of the same version therefore coalesce into one run. A finished task releases its ID immediately (no retained result blocks it), so a later re-queue of the same version is accepted. The sweeper re-enqueues documents left `pending` past a configured age, which covers an enqueue lost after commit. Correctness doesn't depend on dedup: the swap re-checks the hashes under the document row lock, and a run that loses writes nothing (§6.5). Rejected for now: a lease on the document (`indexing_hash` + `indexing_lease_until`); it is the fallback if duplicate embedding cost turns out to matter (§6.5) | Architect (2026-11-16, P1-27 review); **confirmed by owner 2026-11-16** |
| D29 | **Fetch sources.** A fetch is requested with `POST .../documents/{doc}/files/fetch` and a JSON body `{url}`; the document must exist. In one fenced transaction under the document row lock, a `document_file` row (`origin = fetch`, `status = pending`, `source_url`, a pre-assigned `storage_key`, and no `content_hash`, `size_bytes`, or `mime_type`) supersedes the current source, and the document goes `pending` with `index_error` cleared and **`content_hash` set to `NULL`**: there is no received content until the bytes are stored, so an index task for an older version is a stale no-op (O13, §9.6). The response is `200` with the new outcome `fetch_queued`. A worker task (queue job ID `fetch:{file_id}`, deduplicated like D28) fetches the URL **once** through the egress guard (D30), then, in one fenced transaction under the document row lock and only while the row is still current and `pending`, writes the object, marks the row `stored` with its hash, size, and media type, and sets `document.content_hash`; indexing is enqueued after commit. A permanent failure, or a transient one on the final attempt, marks the row `failed` and the document `failed` with a client-safe `index_error`; the previously indexed version keeps serving. D16 extends to fetches: a `PUT` on a document whose current source is a `pending` or `failed` fetch re-queues the fetch (`reindex_queued`). A repeated `POST` with the identical URL while that fetch is still `pending` is coalesced; any other `POST` is a new fetch, so the same URL can be fetched again later (§6.3, §6.4, §6.5, §7) | Architect (2026-11-16, P1-30 design); **confirmed by owner 2026-11-16** (plan O15–O19) |
| D30 | **Egress guard for server-side HTTP requests** (file fetch now, webhook delivery in P1-43). HTTPS only, port 443 by default (configurable allow-list), no userinfo in URLs, no proxies or environment proxy settings, no cookies or credentials sent. DNS is resolved inside the connection step and the socket connects to the validated IP literal (pinned), while TLS still verifies the original host name; a request is refused if **any** resolved address is not public unicast (loopback, private, link-local and cloud metadata, CGNAT, multicast, reserved, unspecified, IPv4-mapped/NAT64/6to4 forms of those, plus a configured deny list). Every redirect hop is re-validated (at most 3 hops, HTTPS only). Responses are streamed with a hard byte cap, uncompressed only, under connect, read, and total deadlines (§6.10) | Architect (2026-11-16, P1-30 design); **confirmed by owner 2026-11-16** (plan O20, O21) |
| D31 | **Sweeper read role.** The B16 `SECURITY DEFINER` sweeper functions are owned by a dedicated `NOLOGIN` role `qumind_sweeper`. The bootstrap creates it and grants it to `qumind_owner` with `INHERIT FALSE, SET TRUE`. It is neither the table owner nor `BYPASSRLS`. It gets column-level `SELECT` only on the columns the sweep predicates read, plus one permissive policy per scanned table, `sweeper_read FOR SELECT TO qumind_sweeper USING (true)`. FORCE RLS therefore still binds every `qumind_owner` session (migrations, purge, admin CLI), and no login role, including `qumind_app`, can read across namespaces except through the 5 functions, which return only `(id, namespace_id)` and skip `purging` namespaces. A catalog test pins the set of `SECURITY DEFINER` functions. Rejected: a policy `TO qumind_owner USING (session_user <> current_user)`, because it also admits any login that does `SET ROLE qumind_owner` and every other definer function the owner might ever own, with whole-row access (§6.3, §6.13; plan B15, B16, P1-38) | Architect (2026-11-17, P1-38 review); **confirmed by owner 2026-11-17** |
| D33 | **Option B: no `assessment` pipeline in Qumind.** The assessment logic (question and answer-key schemas, question prompts, the multiple-choice ambiguity rule, the dedup threshold, the regeneration loop, shortfall, question-quality evals) lives in the client app. Qumind exposes four generic, product-neutral building blocks over `/v1` (§6.8): retrieve chunks, grounded structured generation, grounding verification, and similarity scores. No education or product term appears anywhere in `qumind/`, not only in `core/`. Supersedes A11 and the former §6.8 and §8.2 (plan §6B replaces the old Phase 2) | Owner (2026-11-19, plan O25); drafted by architect |
| D34 | **Sync vs async.** Retrieval (no model call) and similarity scores (one embedding call) are synchronous routes: `POST /v1/namespaces/{ns}/retrievals` and `POST .../similarity/pairs`. Grounded generation and grounding verification are built-in pipelines, `grounded_generation` and `grounding_check`, submitted through the existing jobs API, so they keep idempotency, retries, lease, webhook, usage report, and purge cancellation. Free-text similarity retrieval is not in this phase (O26). Frozen namespaces: retrieval allowed; generation, verification, and similarity `409 namespace_frozen` (O35) | Owner (2026-11-19, plan O26, O27, O35, O36); drafted by architect |
| D35 | **Prompt ownership and client input.** Qumind owns every system prompt (versioned files; `prompt_version` returned in every output; clients cannot pin it, O34). The client sends chunk **IDs**; Qumind loads the text itself, filtered by namespace, allow-list, and served version, and wraps it in delimiters. The client supplies only an `instruction` (length-capped, control characters rejected, reserved delimiters neutralized, placed in a task block) and an output `schema` (a restricted JSON Schema subset with size, depth, and node limits); no system preamble (O32). A client may pick the model role `generator` or `verifier` only (O30). Provenance is Qumind's: `topic_ids` and `document_keys` are derived from the database, `source_chunk_ids` are validated against the task's chunk set, and a chunk that is missing, in another namespace, outside the allow-list, or stale is reported identically (§6.8, §6.10) | Owner (2026-11-19, plan O28 to O32, O34); drafted by architect |
| D36 | **Usage source `request`.** A synchronous model call (similarity) records a `usage_event` with `source = request` and a per-call `request_id`, with no `job_id` and no `document_id`. This extends D20's CHECK and needs a new migration (plan P2B-07). The retrieval route makes no model call and records nothing | Owner (2026-11-19, plan O27); drafted by architect |
| D37 | **Quality guarantee boundary.** Qumind guarantees schema validity, citation validity, derived provenance, grounding-verification verdicts, and measured verifier precision and recall on its own seeded fixtures (English and Indonesian; starting targets: recall and precision at least 95%, Indonesian within 2 points of English). It does not judge a batch: shortfall, regeneration, answer-key correctness, ambiguity, and the thresholds for using client content without human review are the client's (the former plan O2 and O8 question golden set move to the client). Generation verifies each item against its cited chunks by default (`verification: required`); an explicit `none` returns items marked `unverified` (O29). Free-text limits and numbers are configuration (O31); rate limits reuse the per-client-app limiter (O37) | Owner (2026-11-19, plan O29, O31, O33, O37); drafted by architect |
| D38 | **Retrieval route contract details and sync validation errors.** Limits of the sync building blocks are core configuration (`QUMIND_RETRIEVAL__*`, `QUMIND_SIMILARITY__*`); pipeline-only limits stay in the pipeline's settings class (D23). Retrieval limits: configurable `max_collection_keys` (default 20) and `max_tokens` (default 32000; also the default `token_budget`, reported in `metadata.budget_tokens`); fixed `topic_ids` 100, `recent_topic_ids` 200, `path_prefix` 32 keys. The `422 validation_error` reason list is fixed in §6.8 (incl. `input_schema_invalid` with `data.errors` for a body that breaks the request schema); an empty list counts as an absent field. `text` is absent, never `null`, unless requested. A chunk whose served version changes during the request is retried once, then dropped and counted in a WARNING log. No `503 not_ready` on the route. The use case lives in `core/jobs/retrievals.py`, and the generic `validation_error` in `core/errors.py`, so `core/similarity` raises the same error. Job-path `invalid_job_input` gains the shared reasons `input_schema_invalid` and `collection_keys_empty` (§6.7, plan O38) | Owner (2026-11-19, plan O42: architect amendments A-R1 to A-R6 from the P2B-02 review); drafted by architect |
| D39 | **`grounding_check` contract details.** Submission reasons (`chunk_not_found`, `too_many_items`, `too_many_collection_keys`, `too_many_chunks`, `context_too_large`, `duplicate_item_key`, `claim_too_long`, `claim_invalid` with `data.rule`) and configurable limits under `QUMIND_GROUNDING_CHECK_*` (D23); limits re-checked at run time. Run-time failures: a deleted collection or a stale chunk fails the job with `chunks_unavailable` before any model call (`content_not_ready` does not apply); a verifier reply still invalid after 2 repairs fails the whole job with `structured_output_invalid`, not retried, with usage for every attempt reported. Verdict rules: evidence labelled `S1..Sn` and the claim in its own `claim` block, both untrusted; `relied_on_chunk_ids` is a subset of the item's chunks; a `supported` verdict names at least one relied-on chunk; `reason` is sanitized and capped; `prompt_version` is the `core/grounding` bundle ref, pinned in code (§6.8) | Owner (2026-11-19, plan O43: architect proposals from the P2B-04 review); drafted by architect |
| D40 | **Pipelines declare their model roles.** A pipeline registration declares `required_roles`; the API and the worker refuse to start when an installed pipeline needs a model role that is not configured, instead of accepting jobs that can only fail at run time with `model_role_not_configured` (§6.7) | Owner (2026-11-19, plan O44: architect proposal from the P2B-04 review); drafted by architect |
| D41 | **`grounded_generation` contract details.** Prevalidate check order (first failure only); `too_many_collection_keys` added; `count_too_large` per task or per job; schema prompt text shares the instruction budget, delimiters neutralized; context budget `max_context_tokens` less a safety margin (B6). Limits configurable under `QUMIND_GROUNDED_GENERATION_*`, including the client schema limits (`MAX_SCHEMA_*`, defaulting to the D35 values; a deployment that changes them documents this to its clients). Output: `task_key` per task, `returned == len(results) <= requested`, extra items bounded by the reply format (`maxItems: count`, no `excess` reason, locked at release), zero-based `rejected[].index`, non-empty `source_chunk_ids` and `document_keys`, and a `prompt_version` that covers the verification prompt. Sizing rule against the generator's context window (§6.8) | Owner (2026-11-19, plan O45 and O46: architect proposals from the P2B-05 review); drafted by architect |
| D42 | **`grounded_generation` run and verification contract details.** Run re-checks limits and served chunks before any model call (`chunks_unavailable`); per-task generation uses a strict reply envelope `{"items": [...]}` (`maxItems: count`, `schema_placement: user` so client schema text never enters a system prompt, max 2 repairs then whole job fails with `structured_output_invalid`, not retried, matching D39 — same for an unrepairable inline verifier reply). Screening order per item: `schema_invalid` → `uncited` → `citation_outside_context` → inline verification (when `verification: required`). **Mixed citations rejected:** any item citing at least one unshown label is rejected with `citation_outside_context` (unknown labels are never silently stripped; amends plan B25). **Split verification rejection reasons:** `RejectionReason` is `schema_invalid`, `uncited`, `citation_outside_context`, `unsupported` (verifier verdict `unsupported`), and `insufficient` (verifier verdict `insufficient`), locked at release. Deterministic output ordering (`tasks` in input order, `results` in reply order, `rejected` sorted by zero-based `index`, deduplicated `source_chunk_ids`/`topic_ids`/`document_keys` in first-seen order). `prompt_version` is the code-pinned `grounded_generation.v1` bundle including `grounding_check.v1`. Run settings (`QUMIND_GROUNDED_GENERATION_*`): `max_output_tokens_per_result` (400, plus 64-token envelope allowance), `task_concurrency` (2), `verification_concurrency` (4), `verifier_max_output_tokens` (512); sizing counts the client schema twice (user prompt and `response_format`). Documented limitations: `document_keys` are unique per collection, not across collections (correlate via `source_chunk_ids`; additive `documents: [{collection_key, document_key}]` can be added later without breaking `/v1`); inline verification evaluates each item's serialized `data` as one claim (`verification_fields` deferred; workaround: `verification: none` + `grounding_check` per field) (§6.8, §7) | Owner (2026-11-19, plan O47: finalized P2B-06 review decisions); drafted by architect |

> **D32 is reserved** for the purge-mechanics text (plan O24, still open). Decision numbers D33 to D38 were assigned around it.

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
│ pipelines/  grounded_generation · grounding_check (v1)         │
│             later: doc_qa · summarize · extract                │
│ core/       auth · tenancy · documents · ingestion · topics    │
│             retrieval · llm (incl. embedder) · jobs · metering │
│             grounding · similarity · db                        │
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
├── qumind/core/{auth,tenancy,documents,ingestion,topics,retrieval,grounding,similarity,llm,jobs,metering,net,db}
├── qumind/pipelines/{grounded_generation,grounding_check}/{config.py,schemas.py,pipeline.py,prompts/}
├── qumind/{api,worker,cli}/
├── migrations/  evals/  tests/{unit,integration,fakes}/  docs/{specs,plans}/
```

There is no separate `embeddings` module: the embedder is a model **role** in `core/llm` (§6.9), like the generator and verifier.

**Dependency rule:** `api|worker|cli → pipelines → core`. `core` never imports `pipelines`; pipelines never import each other.

**Stack:** Python 3.12, uv, FastAPI, Pydantic v2, SQLAlchemy 2 async + asyncpg, Alembic, pgvector, Redis-backed queue (arq or Dramatiq, chosen in the plan), pypdfium2 (PDF), markdown-it-py, httpx, structlog + OpenTelemetry, ruff, mypy --strict, pytest + testcontainers.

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

Tables fall into three isolation groups. Wherever RLS applies, it is the **second** line of defense: every query also filters explicitly on `namespace_id` (or, for `namespace`, on `client_app_id` or its own `id`).

- **Control plane: `client_app`, `api_key`.** No `namespace_id` and no RLS, because API-key resolution has to run before any namespace is known. The app's database role has `SELECT` only. Rows are written by the operator through the admin CLI, using the privileged role (D14).
- **Namespace registry: `namespace`.** RLS policy (D24): `client_app_id = NULLIF(current_setting('app.client_app_id', true), '')::uuid OR id = NULLIF(current_setting('app.namespace_id', true), '')::uuid`. A client-app context sees only that client app's namespaces; a namespace context sees only its own row. With neither setting, no row is visible (fails closed). API request paths set `app.client_app_id` to resolve the namespace, then both settings once it is resolved. Workers and sweeper-dispatched items set only `app.namespace_id`, which is enough for the write fence (§6.13). The app role has `UPDATE` on `namespace`, because the write fence's `SELECT ... FOR SHARE` requires it (§6.13).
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
document_file  (id, namespace_id, document_id, origin[inline|upload|fetch], storage_key,
                mime_type NULL, size_bytes NULL, content_hash NULL, source_url NULL,
                status[pending|stored|failed], superseded_at NULL, created_at)
                -- hash, size, mime set iff stored; source_url iff origin = fetch;
                -- only fetch rows may be pending or failed (D29)
                                                    UNIQUE (namespace_id, document_id)
                                                      WHERE superseded_at IS NULL  -- D26
storage_deletion (id, namespace_id, storage_prefix, attempts, next_attempt_at, last_error,
                created_at)                         -- outbox for stored-file deletes (D18)
chunk          (id, namespace_id, collection_id, document_id, ordinal, content_hash, text,
                token_count, embedding vector(N), embedding_model, created_at)
topic          (id, namespace_id, collection_id, label, description,
                embedding vector(N), embedding_model, document_count, created_at)
topic_alias    (old_topic_id, namespace_id, canonical_topic_id, created_at)
topic_chunk    (topic_id, chunk_id, namespace_id, weight)
job            (id, namespace_id, client_app_id, pipeline, idempotency_key, request_fingerprint,
                status[queued|running|succeeded|failed|cancelled], input JSONB, output JSONB,
                error JSONB, attempts, created_at, started_at, finished_at)
                                                    UNIQUE (client_app_id, idempotency_key)
webhook_delivery (id, job_id, namespace_id, attempt, status, response_code, next_attempt_at)
usage_event    (id, namespace_id, source[job|indexing|request], job_id NULL, job_attempt NULL,
                document_id NULL, document_key NULL, collection_key NULL, request_id NULL,
                role, model, input_tokens, output_tokens, duration_ms, cost_micros, currency,
                created_at)
                CHECK (source = 'job'      AND job_id, job_attempt NOT NULL
                                           AND document_id, document_key, collection_key, request_id NULL
                    OR source = 'indexing' AND document_id, document_key, collection_key NOT NULL
                                           AND job_id, job_attempt, request_id NULL
                    OR source = 'request'  AND request_id NOT NULL
                                           AND job_id, job_attempt, document_id, document_key, collection_key NULL)
```

Notes:
- **Secrets.** `api_key.key_hash` is a keyed hash; the plaintext key is shown once and never stored. `key_prefix` is a non-secret prefix kept for display and support. `client_app.webhook_secret` must be recoverable to sign deliveries, so it is stored **encrypted** (with a key from configuration), never hashed and never in plaintext.
- **Indexed version.** `document.content_hash` is the latest content received; `document.indexed_content_hash` is the version retrieval serves. Each chunk carries the `content_hash` of the version it came from, and retrieval reads only chunks whose `content_hash` equals their document's `indexed_content_hash`. Re-indexing builds and embeds the new chunks outside any transaction, then inserts them, swaps `indexed_content_hash`, and deletes the old chunks and their topic links in one transaction (D28). This is how §6.4 rule 2 holds. A failed indexing run sets `status = failed` and records a client-safe `index_error`.
- **Content source** (D25, D26). Every content version, inline or file, is a `document_file` row plus an immutable stored object under the document's storage prefix. The row with `superseded_at IS NULL` is the current source; superseded rows and their objects are kept (D21; inline versions, see §9.5). `status = pending` exists for fetch URLs not yet fetched and `failed` for fetches that gave up (§6.4 rule 4, D29); inline and uploaded sources are written `stored`. A pending or failed fetch row is the current source, has a pre-assigned `storage_key` but no `content_hash`, `size_bytes`, or `mime_type`, and while it is current `document.content_hash` is `NULL`. So `document.content_hash` always equals the current row's `content_hash`. A fetch row's object is written only while the row is `pending`, inside the transaction that marks it `stored`; after that it is immutable like every other object. The `document` table has no content column.
- **`chunk.collection_id`** is denormalized from the document so that vector search applies the namespace and collection allow-list filters on the chunk row itself, in the same statement as the distance ordering.
- `embedding_model` on every vector row allows a later model change via background re-embedding. Queries filter by the active model.
- **`usage_event`** is a ledger (D20): one row per model call, including failed attempts. `source` (a `StrEnum`, `job`, `indexing`, or `request`) says what the call was for, and the CHECK is built on it. `job` rows set `job_id` and `job_attempt`. `indexing` rows (embedding, topic extraction) set `document_id`, plus `document_key` and `collection_key` (D22), text snapshots of the document's and its collection's external keys at call time, so the row stays readable after the document or collection is deleted. `request` rows (D36) come from synchronous model calls such as similarity scores: they set a per-call `request_id` and neither `job_id` nor `document_id`.
  - `document_id` deliberately has **no foreign key**. `CASCADE` would delete history, `SET NULL` would violate the CHECK, and `RESTRICT` would block document deletes.
  - `job_id` keeps its foreign key: jobs are deleted only by purge, which deletes usage rows first. `namespace_id` keeps its foreign key and RLS.
  - Usage rows survive document and collection deletes and are removed only by namespace purge (D11). Indexing usage is recorded, but no v1 route exposes it yet.
- `cost_micros` is an integer (millionths of a currency unit), never a float. With local models it's an **estimate**: tokens × a configured internal rate per model. The rates and the currency are configuration (D13). `duration_ms` tracks real GPU time.
- `job.request_fingerprint` is a hash of the submitted request. It distinguishes a true retry from a conflicting reuse of an `idempotency_key` (§6.7).
- `job.status = cancelled` is **internal**. Only purge sets it (§6.13), and it is never exposed, because the namespace already returns `404` by then and the row is deleted shortly after. Webhook and `GET job` statuses are unchanged.
- **`storage_deletion`** is the outbox for deleting stored files after a document or collection delete (D18, §6.4 rule 10). Storage keys are built from internal IDs (`{client_app_id}/{namespace_id}/{collection_id}/{document_id}/{file_id}`), so each deleted document or collection gets exactly one row holding its prefix, and re-creating a document or collection with the same external key gets a new prefix. Like every namespaced table it has `namespace_id NOT NULL`, a foreign key, and RLS. The worker finds due rows through a narrow `SECURITY DEFINER` function that returns only `(id, namespace_id)`, then processes each row in its own RLS context.
- Indexes: HNSW (`vector_cosine_ops`) on `chunk.embedding` and `topic.embedding`; btree on `(namespace_id, collection_id)` and `(namespace_id, document_id)`.
- Deletes of documents and collections are hard deletes of their rows, chunks, topic links, and file rows. Their stored files are deleted after commit through `storage_deletion` (D18). Usage events are kept. Namespace purge is a hard delete of everything, including stored files (§6.13).

### 6.4 Ingestion API

Authenticated by `Authorization: Bearer <api key>`. `{ns}`, `{col}`, and `{doc}` are client-supplied external keys.

```
PUT    /v1/namespaces/{ns}                                   ensure namespace exists
POST   /v1/namespaces/{ns}/freeze | /unfreeze                frozen: data kept, ingestion allowed, new jobs rejected (409)
DELETE /v1/namespaces/{ns}                                   purge everything (async hard delete, 202)
PUT    /v1/namespaces/{ns}/collections/{col}                 upsert collection
DELETE /v1/namespaces/{ns}/collections/{col}
PUT    /v1/namespaces/{ns}/collections/{col}/documents/{doc}         upsert (markdown/text, path, metadata, source_updated_at)
POST   /v1/namespaces/{ns}/collections/{col}/documents/{doc}/files   attach file (multipart upload)
POST   /v1/namespaces/{ns}/collections/{col}/documents/{doc}/files/fetch   attach file by HTTPS URL (D29)
DELETE /v1/namespaces/{ns}/collections/{col}/documents/{doc}
GET    /v1/namespaces/{ns}/collections/{col}/status          indexing progress
GET    /v1/namespaces/{ns}/collections/{col}/topics          list canonical topics (cursor-paginated)
```

Behavior:
1. Upserts are **idempotent**: an unchanged `content_hash` on an indexed document does nothing. A changed `path` or metadata with the same content updates them without re-embedding. The one exception is a document that still needs indexing, which is re-queued (rule 6, D16).
2. A changed document is re-indexed **asynchronously**. Retrieval keeps serving the previous version until the new one is indexed.
3. Out-of-order delivery: the higher `source_updated_at` wins; stale updates are ignored.
4. **File fetch** (D29, D30). File fetch URLs must be HTTPS and are fetched once by the worker; Qumind stores the file under its own storage key. The document must already exist (`PUT` it first; `404` otherwise), like an upload.
   - The request is checked syntactically only: an absolute `https` URL of at most 2048 characters, an allowed port, no userinfo, and not an IP literal outside the public range. A violation is `422 invalid_fetch_url`. DNS is not resolved in the request; the worker checks resolved addresses at connect time.
   - The response is `200 {document_key, status: pending, outcome: fetch_queued}`. The fetch row becomes the current source at once (D26), so a later inline `PUT` or upload supersedes it, and the fetch then stores nothing.
   - The fetched response must be `200`, uncompressed, within the file size limit (checked against `Content-Length` and while streaming), and its `Content-Type` must be on the parser allow-list. No content sniffing.
   - Failures are recorded on the document as `index_error` (the request has already succeeded): `fetch_blocked` (the URL or a redirect leads to a disallowed address, port, or scheme), `fetch_failed` (`data.reason`: `http_status` with `data.http_status`, `timeout`, `connection_failed`, `dns_failed`, `tls_failed`, `too_many_redirects`, `content_encoding`), `file_too_large`, `unsupported_media_type`, or `empty_file`. Transient failures (timeouts, connection and DNS errors, HTTP 408, 429, 500, 502, 503, 504) are retried by the queue with the job attempt limit; everything else fails at once. `index_error` never contains the URL.
5. **Content source.** A document's content comes from **either** inline `content` (markdown or text) on the `PUT`, **or** exactly one attached file. Attaching a file replaces the current content source. The previous original file, if any, is kept and is no longer the content source (D21); the same holds when inline `content` replaces a file. A `PUT` that omits `content` updates only `path`, title, and metadata, and leaves the current content source as it is. A document created with no `content` and no file stays `pending` until content arrives.
   - Inline `content` is stored as an original in the file store (D25). An optional `content_type` (`text/markdown`, the default, or `text/plain`) picks the parser. It is not part of the hash, so changing only `content_type` with identical bytes does not re-index.
   - Exactly one source is current (D26). New content (a changed hash) supersedes the current source in the same transaction; unchanged or stale content writes nothing.
   - Omitted fields are left unchanged. An explicit `"title": null` clears the title; explicit `null` for `content`, `path`, or `metadata` is a `422` (D27).
6. **`PUT document` response.** Always `200 {document_key, status, outcome}`, where `outcome` is one of `created`, `content_changed`, `reindex_queued`, `metadata_changed`, `unchanged`, or `stale_ignored` (a stale `source_updated_at`, rule 3). The fetch route (rule 4) returns the same shape with `fetch_queued`.
   - **`reindex_queued`** (D16): the submitted content is unchanged, or the `PUT` omits `content` (metadata only), but the document's `status` is `failed` or its `content_hash` differs from its `indexed_content_hash`. Indexing is queued again, `status` returns to `pending`, and `index_error` is cleared. When the current source is a `pending` or `failed` fetch, the fetch is queued again instead (a `failed` row returns to `pending`) (D29).
   - While the current source is an unfetched fetch, `content_hash` is `NULL`, so any inline `content` or upload counts as new content (`content_changed`) and supersedes the fetch.
   - `outcome` is documented in `/v1` as an **extensible** enum: clients must tolerate values they don't know, so adding one is non-breaking.
   - When more than one outcome applies, the first in this order wins: `stale_ignored`, `created`, `content_changed`, `reindex_queued`, `metadata_changed`, `unchanged`. A path or metadata change in the same request is applied whatever the outcome, except `stale_ignored`.
   - Re-queuing is safe to repeat: indexing runs for one document are serialized, and a run for a content hash that is already indexed does nothing (§6.5).
7. **Frozen namespaces still accept ingestion** (D10). Freeze only blocks new jobs.
8. **Limits** (D19). Maximum document size, file size, chunks per document, and request body size are configured. Nothing is ever truncated.
   - An oversized request body, inline document, or file gets `413`.
   - Chunk count is only known while indexing. A document over the chunk limit fails indexing (`status = failed`, `index_error` code `too_many_chunks`, §6.5). The request itself succeeds.
   - File types outside the allow-list get `415 unsupported_media_type`.
   - Malformed requests get `400`, and value-level violations get `422` (§6.12).
9. **Topic listings** return canonical topics only, and hide topics whose `document_count` is 0 (topics no longer linked to any document).
10. **Deletes** (D18). Deleting a document or collection hard-deletes its rows, chunks, topic links, and file rows. The same transaction writes a `storage_deletion` outbox row for the stored-file prefix (§6.3). After commit, an idempotent worker step deletes every file under that prefix and then removes the outbox row. A sweeper retries rows left behind by a crash. Usage events are kept (D20). Deletes are allowed on frozen namespaces (D10).

### 6.5 Indexing

1. **Parse:** read the bytes of the current source (D26), and check that their SHA-256 equals the expected content hash. The parser is chosen by the source's `mime_type`: markdown/text as-is; PDF → text (pypdfium2). Images are ignored in v1. A missing object or a hash mismatch fails the run with `index_error` code `source_unavailable`, unless the document's `content_hash` has moved on, in which case the run is stale and does nothing. While a fetch is pending or failed, `content_hash` is `NULL`, so every index task for that document is stale and does nothing, and it never changes `status` (O13, D29). Indexing starts from the task the fetch enqueues once the bytes are stored.
2. **Chunk:** structure-aware (headings, then paragraphs), 300–800 tokens with small overlap. Each chunk keeps its document `path`. A document over the configured chunk limit fails with `index_error` code `too_many_chunks`, never truncated (D19).
3. **Embed** with the `embedder` role. Every embedding and topic-extraction call is metered against the document (§6.3).
4. **Extract topics:** per document, the `topic_extractor` returns 3–10 topics `{label, description, chunk_ordinals}` via structured output.
5. **Merge per collection:** a topic whose embedding is within a tuned threshold of an existing topic merges into it; the old ID gets a `topic_alias`. APIs always return canonical topic IDs and resolve aliases on input.
6. Swap in the new version atomically (§6.3, *Indexed version*) and mark the document `indexed`: one transaction inserts the new chunks, deletes the other versions' chunks, and sets `indexed_content_hash`. It holds the document row lock while it bulk-inserts up to the configured chunk limit, which is acceptable. A document-level failure in steps 1–5 (see *Failure classification* below) marks it `failed` with `index_error`, removes any leftover chunks of the failed version (never the served version), and leaves the previously indexed version, if any, being served. A later `PUT`, even with the same content, re-queues it (`reindex_queued`, §6.4 rule 6, D16).

A run whose expected content hash is already the `indexed_content_hash`, or is no longer the document's `content_hash`, does nothing. Only the swap is serialized per document: steps 1–5 hold no transaction across file reads or model calls, so the per-document lock cannot cover them, and two runs for the same version can overlap there. The swap re-checks the hashes under the document row lock (`FOR UPDATE`). A run that finds a newer `PUT`, or the same version already swapped in by another run, writes nothing, because its chunks are only inserted inside the swap. Duplicate build work (and its embedding cost) is bounded by deduplication at enqueue: one queued or running task per document version (D28). Indexing writes go through the namespace write fence (§6.13). `index_error.code` is an extensible enum, like `outcome` (§6.4 rule 6).

**Failure classification.** A failure caused by this document's content or this version's model output marks the document `failed`: unparseable or empty documents, `too_many_chunks`, `source_unavailable`, an invalid model response (`model_response_invalid`) or an embedding with non-finite values (`embedding_not_finite`), and a model request rejected as malformed or too large (`model_request_rejected` for HTTP 400, 413, 422). `model_unavailable` is transient: the queue retries the task (the same attempt limit as jobs, §6.7), and only the final attempt marks the document `failed` with `model_unavailable`. A rejection for 401, 403, or 404 is a deployment fault, not a document fault. It is not retried and does not mark the document; the task fails loudly, and the document stays `pending` until the sweeper re-enqueues it after the fault is fixed (D28). A purge (`namespace_purging`) ends the task with no write and no retry.

### 6.6 Retrieval strategies (`core/retrieval`)

| Strategy | Use | How |
|---|---|---|
| `full_scope` | The scope fits the token budget | All chunks in scope, in path order |
| `coverage` | Large scope, no query | Split the token budget across top-level path groups in proportion to size, with a minimum per group. Within each group, pick topics not in `recent_topic_ids`, then each topic's best chunks. If there are more groups than the budget (or the requested output size) can represent, represent as many as fit, prefer groups and topics not in `recent_topic_ids`, and report the rest as `uncovered_group_keys` in the retrieval metadata. Evenness then holds **across a series of jobs**, not inside one |
| `targeted` | Given topic IDs | Resolve aliases to canonical IDs. Each topic's linked chunks, plus vector search with the topic embedding for other chunks in the allowed collections that cover it; dedupe; fit to budget. Topic IDs that are unknown, outside the namespace or allow-list, or orphaned (`document_count = 0`) are dropped and reported in the retrieval metadata. If **all** of them are dropped, the request fails with `reason: no_usable_topics` (`invalid_job_input` on jobs, `validation_error` on the sync route, §6.8) |
| `similarity` | Free-text query (`doc_qa`, later) | Hybrid search: vector + Postgres full-text, then `reranker` |

All strategies take `namespace_id` plus an **explicit collection allow-list** from the request, and filter on both **before** ranking. Qumind never widens the allow-list. Pipelines include the retrieval metadata (dropped topic IDs, `uncovered_group_keys`) in their job output metadata. Clients reach the same strategies through `POST /v1/namespaces/{ns}/retrievals` (§6.8).

### 6.7 Jobs & webhooks

```
POST /v1/namespaces/{ns}/jobs        {pipeline, idempotency_key, input}  → 202 {job_id}  (200 + original job on a repeat)
GET  /v1/namespaces/{ns}/jobs/{id}   → status, output | error, usage
```

**Pipelines are plugins.** Each pipeline registers a name, an input schema, an output schema, and `run(ctx, input)`. It may also declare an optional `prevalidate(ctx, input)` for cheap checks at submission time, such as whether the collections exist or the topic IDs are known. `core.jobs` knows nothing else about a pipeline. The built-in pipelines are `grounded_generation` and `grounding_check` (§6.8, D33, D34); everything product-specific is a client concern.

**Required model roles (D40).** A registration also declares `required_roles`, the model roles its runs call (for example `grounding_check`: `verifier`; `grounded_generation`: `generator` and `verifier`). At startup, the API and the worker check every installed pipeline's `required_roles` against the configured roles and refuse to start, naming the pipeline and the missing role, when one is not configured. A deployment therefore never accepts a job that can only fail with `model_role_not_configured`. `core.jobs` checks only that the roles are configured; it still knows nothing about what a pipeline does.

**Submission**, in order:
1. The namespace must be active. A frozen namespace gets `409 namespace_frozen`.
2. `input` is validated against the pipeline's input schema, then `prevalidate` runs if declared. Either failure returns `422 invalid_job_input` with `data.reason`. Reasons shared by every pipeline: `input_schema_invalid` (the input breaks the pipeline's input schema), `collection_keys_empty`, `collection_keys_not_found`, and `no_usable_topics`; each pipeline adds its own (§6.8). The `reason` set is extensible, so a new value is non-breaking (plan O38).
3. **Idempotency.** `idempotency_key` is unique per client app. A repeat of the same request in the **same** namespace returns the original job (`200`), so a client never pays twice. The same key used in a **different** namespace, or with a different request body, returns `409 idempotency_key_conflict`.

Readiness is checked at **run time**, not at submission: jobs on collections with no indexed documents fail with `content_not_ready`.

**Freeze** (D10): jobs already queued or running when a namespace is frozen run to completion and deliver their webhooks.

**Purge** (D17): queued jobs are cancelled, running jobs stop at their next step boundary, and neither gets a webhook (§6.13). Pipelines mark their step boundaries by calling a context checkpoint provided by `core.jobs`; `core.jobs` also checks before each attempt and before writing output.

**Retries:** up to 3 attempts for transient model or server errors, then `failed` with `model_unavailable`. Items that fail validation or verification are rejected and reported with a reason code (§6.8), not retried; regeneration is the client's decision (D37).

**Usage** (D12): the `usage` reported in `GET job` and the webhook covers **every attempt**, failed ones included (the true cost), with totals plus a per-attempt breakdown. The exact field shape is defined by the versioned Pydantic models and the committed OpenAPI snapshot.

**Webhook (v1 payload).** When a job reaches a terminal status (`succeeded` or `failed`), Qumind POSTs to the client app's webhook URL. Jobs cancelled by a purge get no webhook.

```json
{
  "event": "job.completed",
  "version": 1,
  "delivery_id": "uuid",
  "job_id": "uuid",
  "namespace": "namespace external key",
  "pipeline": "grounded_generation",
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

### 6.8 Built-in building blocks (D33 to D37)

Four generic blocks, all under a namespace. None knows what the client's output means. Design and rationale: `docs/specs/2026-11-19-option-b-primitives.md`.

**Conventions.** Every route is under `/v1/namespaces/{ns}`; another client app's namespace, or one being purged, is `404`. Collections are named by external key (`collection_keys`) and resolved to IDs inside Qumind; one unknown key rejects the whole input, and the allow-list is never widened or silently shrunk. A chunk ID is valid only while its document's served version is current; after a re-index or delete it is "not found". Sync routes answer `422 validation_error` and jobs answer `422 invalid_job_input`, both with `data.reason`. Limits are configuration, enforced at submission and never truncating (D38): pipeline-only limits live in the pipeline's own settings class (prefixes `QUMIND_GROUNDED_GENERATION_` and `QUMIND_GROUNDING_CHECK_`, D23); limits of the sync building blocks live in core config under `QUMIND_RETRIEVAL__*` and `QUMIND_SIMILARITY__*`.

**1. Retrieve chunks (sync).** `POST /v1/namespaces/{ns}/retrievals` with `collection_keys`, `strategy` (`auto`, `full_scope`, `coverage`, `targeted`), `path_prefix`, `topic_ids` (required for `targeted`), `recent_topic_ids`, `token_budget`, `max_groups`, and `include_text` (default false). `auto` is the planner: `full_scope` if the scope fits the budget, otherwise `coverage`. A forced `full_scope` that does not fit is `422` (`scope_too_large`). `targeted` follows §6.6 and A12 (all topics dropped: `422` `no_usable_topics`). No model call, no `usage_event`, no `idempotency_key`. Allowed on a frozen namespace.
- *Limits (D38).* Configurable: `collection_keys` at most `max_collection_keys` (`QUMIND_RETRIEVAL__MAX_COLLECTION_KEYS`, default 20); `token_budget` at most `max_tokens` (`QUMIND_RETRIEVAL__MAX_TOKENS`, default 32000). Fixed: `topic_ids` at most 100, `recent_topic_ids` at most 200, `path_prefix` at most 32 keys. An omitted `token_budget` defaults to the configured maximum, and `metadata.budget_tokens` reports the budget applied.
- *Response.* `chunks` (`chunk_id`, `collection_key`, `document_key`, `ordinal`, `heading_trail`, `path_keys`, `token_count`, canonical `topic_ids`, and `text`), `strategy_used`, `embedding_model`, and `metadata` (`dropped_topic_ids`, `uncovered_group_keys`, `total_tokens`, `budget_tokens`). `text` is absent from each chunk (never `null`) unless `include_text` is true. A chunk whose served version changed during the request is not returned: the implementation retries the retrieval once, then drops the chunks still missing and logs a WARNING with their count (never their IDs or text).
- *Errors.* `404` (another client app's namespace, or purging); `409 content_not_ready` when the allow-list holds no indexed document; `422 validation_error` with `data.reason` in `collection_keys_not_found`, `scope_too_large`, `no_usable_topics`, `token_budget_too_large`, `too_many_collection_keys`, `topic_ids_required`, `field_not_allowed` (with `data.fields`, for a field the chosen strategy does not accept), and `input_schema_invalid` (with `data.errors`, for a body that breaks the request schema: missing or mistyped fields, values out of range, unknown fields); `429`. An empty list counts as an absent field (so empty `topic_ids` on `targeted` is `topic_ids_required`, and empty `recent_topic_ids` on `full_scope` is not `field_not_allowed`).

**2. Grounded structured generation (job `grounded_generation`).** Input: `collection_keys`; `schema` (one result, restricted subset); `tasks[]` of `{task_key, instruction, chunk_ids, count}`; `model_role` (`generator` or `verifier`); `verification` (`required` by default, or `none`). Defaults: at most 25 tasks, 40 chunks per task, 20 results per task, 100 results per job, 4000 characters of instruction, source tokens per task within a configured budget. Output per task: `task_key`, `requested`, `returned`, `results[]` of `{data, source_chunk_ids, topic_ids, document_keys, grounding: {status: supported | unverified}}`, and `rejected[]` of `{index, reason}` with `reason` in `schema_invalid`, `uncited`, `citation_outside_context`, `unsupported`, `insufficient` (D42); plus `prompt_version`. The model returns `data` and short source IDs (`S1..Sn`); Qumind validates each item alone against the client schema, requires at least one citation and rejects any item that cites an unshown label (D42; unknown labels are never silently stripped), maps the shown labels back to chunk UUIDs, derives `topic_ids` and `document_keys` from the database, and (when `required`) has the `verifier` check each item's `data` against its cited chunks only. `returned < requested` is not a failure. The job fails only on `model_unavailable` (after retries), `chunks_unavailable` (a listed collection was deleted or a chunk stopped being served before the run, detected before any model call; `content_not_ready` does not apply once chunks were served at submission, matching D39), `structured_output_invalid` (an unrepairable generator or inline verifier reply after 2 repairs; whole job fails, not retried, with usage for every attempt reported, matching D39, D42), `job_timeout`, and the generic job codes. Submission errors (`invalid_job_input`, `data.reason`): the shared reasons in §6.7 (`input_schema_invalid`, `collection_keys_empty`, `collection_keys_not_found`), and `chunk_not_found`, `schema_not_allowed` (with a JSON path), `instruction_invalid`, `too_many_tasks`, `too_many_chunks`, `count_too_large`, `context_too_large`, `duplicate_task_key`, and `too_many_collection_keys` (D41).
- *Submission (D41).* `prevalidate` checks in this order and reports the first failure only: (1) counts and limits (`too_many_tasks`, `too_many_collection_keys`, then per task in input order `duplicate_task_key`, `too_many_chunks` counted after duplicate IDs in the task are removed, and the per-task `count_too_large`, then the per-job `count_too_large`); (2) the client schema (`schema_not_allowed`); (3) each instruction (`instruction_invalid`); (4) the collection keys; (5) one chunk read over every task's IDs (`chunk_not_found`); (6) each task's source tokens (`context_too_large`). No model call is made. `count_too_large` has two forms: per task (`data.task_key`, `data.max_count_per_task`) and per job (`data.total_count`, `data.max_total_count`). An instruction's length (characters after Unicode NFC normalization) plus the schema's prompt text (`title` and `description` after cleaning) must be at most `max_instruction_chars`; otherwise `instruction_invalid` with `data.rule: too_long`, `data.task_key`, `data.max_instruction_chars`, and `data.schema_prompt_chars`. Reserved delimiters in an instruction are neutralized, not refused. `context_too_large` carries `data.task_key`, `data.tokens`, and `data.budget_tokens`; the budget is `max_context_tokens` less `context_safety_margin_percent`, counted from stored chunk token counts (plan B6).
- *Limits (D41, D42).* Configurable under `QUMIND_GROUNDED_GENERATION_*` (D23), with defaults: `max_tasks` 25, `max_chunks_per_task` 40, `max_count_per_task` 20, `max_total_count` 100, `max_collection_keys` 20, `max_instruction_chars` 4000, `max_context_tokens` 16000, `context_safety_margin_percent` 10 (allowed 0 to 90; 14400 effective source tokens per task by default), `max_output_tokens_per_result` 400 (plus a fixed 64-token reply-envelope allowance per task call), `task_concurrency` 2 (tasks of one job generated at once; role cap still applies), `verification_concurrency` 4 (items of one task verified at once; `verifier` role cap still applies), and `verifier_max_output_tokens` 512. The client schema limits are also configurable, as `MAX_SCHEMA_*` settings that default to the values in the *Client schema* paragraph below; a deployment that changes them documents this to its clients. `run` repeats every check against the configuration and the data at run time; a listed collection or a chunk no longer served fails the job with `chunks_unavailable` before any model call (as in D39).
- *Run & screening (D42).* Per task (bounded by `task_concurrency`), Qumind renders the task's chunks as code-built source blocks labelled `S1..Sn` (chunk UUIDs never reach the model), the sanitized instruction in a code-built `<task>` block, and the normalized client schema in the user turn and the reply format (`schema_placement: user`, so client text never enters a system message). The reply envelope `{"items": [...]}` (with `maxItems: count` and `cited_source_ids` constrained to the task's shown labels, `minItems: 1`) is validated strictly with at most 2 repair retries; an unrepairable generator reply (or an unrepairable inline verifier reply) fails the whole job with `structured_output_invalid`, not retried, with usage for every attempt reported (matching D39). Each item in the reply is then screened independently in strict order, dropping failing items (never fixing or returning them): (1) `schema_invalid` — the item is not `{data, cited_source_ids}` (with string labels) or `data` fails validation against the normalized client schema; (2) `uncited` — `cited_source_ids` is empty; (3) `citation_outside_context` — `cited_source_ids` contains **any** label not among the task's shown labels `S1..Sn`, including mixed citations that combine a shown label with an unknown label (unknown labels are never silently stripped; amends plan B25); (4) inline verification (when `verification: required`, bounded by `verification_concurrency`) — the `verifier` checks the item's serialized `data` as one claim against **only** its cited chunks via `core/grounding`: `supported` keeps the item with `grounding.status: supported`, `unsupported` rejects it with reason `unsupported`, and `insufficient` rejects it with reason `insufficient`. When `verification: none`, surviving items are kept with `grounding.status: unverified`. *Single-claim verification:* inline verification judges each item's serialized `data` as a single claim (`verification_fields` is deferred); clients needing per-field verification can run `grounded_generation` with `verification: none` and then call `grounding_check` per field against each result's `source_chunk_ids`.
- *Output (D41, D42).* Each task result carries `task_key`. `returned` equals the number of `results` and is at most `requested`: the reply format bounds the items array of each task to `maxItems: count`, so extra items are never produced and there is no `excess` rejection reason. `RejectionReason` has five values — `schema_invalid`, `uncited`, `citation_outside_context`, `unsupported`, and `insufficient` — locked at release. Ordering is deterministic: `tasks` are in input order, `results` are in reply order, `rejected` is sorted by zero-based `index` (the item's position in the model's reply for that task), and `source_chunk_ids`, `topic_ids`, and `document_keys` are deduplicated in first-seen order from the cited chunks. Every result has a non-empty `source_chunk_ids` and a non-empty `document_keys`; `topic_ids` may be empty. Results carry no fields beyond those listed. `prompt_version` is the code-pinned `grounded_generation.v1` bundle ref (`prompts/manifest.yaml`), which explicitly includes `grounding_check.v1`; the generator refuses to load on a ref or included-ref mismatch. *`document_keys` across collections:* a `document_key` is unique per collection, not across collections; when a job spans multiple collections that share a `document_key`, `document_keys` does not carry the collection key. Clients needing disambiguation across collections can correlate via `source_chunk_ids`. An additive `documents: [{collection_key, document_key}]` field can be added later without breaking `/v1`.
- *Sizing (D41, D42).* The source budget, Qumind's prompt, the client schema counted **twice** (once serialized in the user prompt text and once in `response_format`), and the output cap (`max_output_tokens_per_result` × `count`, plus the 64-token reply envelope) must fit the generator's context window. Inline verification shows the verifier only an item's cited chunks, which always fit the task budget; per-job verifier fan-out can reach `task_concurrency` × `verification_concurrency` (default 2 × 4 = 8) concurrent calls, bounded by the gateway's `verifier` role cap. The generation budget and `grounding_check`'s `max_source_tokens_per_item` (16000, no safety margin, D39) are separate settings of separate pipelines; size both against the context windows of the models that serve them.

**3. Grounding verification (job `grounding_check`).** Input: `collection_keys` and `items[]` of `{item_key, claim, chunk_ids}` (at most 50 items, 2000 characters per claim, 20 chunks per item). Output: per item `verdict` (`supported`, `unsupported`, `insufficient`), a short model-written `reason` (at most 300 characters, control characters stripped, untrusted, never acted on), and `relied_on_chunk_ids` (a validated subset); plus `prompt_version`. The `verifier` sees only the item's own chunks and the claim. It does not answer blind or judge ambiguity; a client wanting those writes them as `grounded_generation` tasks with `model_role: verifier` and `verification: none`.
- *Submission (D39).* `422 invalid_job_input` reasons: the shared reasons in §6.7, plus `chunk_not_found` (`data.chunk_ids`, only IDs the client sent), `too_many_items`, `too_many_collection_keys`, `too_many_chunks` (counted after duplicate IDs in the item are removed), `context_too_large` (the stored token counts of the item's chunks add up to more than `max_source_tokens_per_item`), `duplicate_item_key`, `claim_too_long` (`data.rule: too_long`, `data.max_claim_chars`), and `claim_invalid` (`data.rule`: `empty` or `invalid_character`, a control character other than newline or tab). Reasons about one item carry `data.item_key`. A claim's length is counted in characters after Unicode NFC normalization; the claim text is never echoed.
- *Limits (D39).* Configurable under `QUMIND_GROUNDING_CHECK_*` (D23), with defaults: `max_items` 50, `max_claim_chars` 2000, `max_chunks_per_item` 20, `max_collection_keys` 20, `max_source_tokens_per_item` 16000 (must fit the verifier model's context window with the prompt and the reply), `max_output_tokens` 512 (reply budget of one verifier call), and `item_concurrency` 4 (items of one job verified at once; the `verifier` role's concurrency cap still applies). `run` repeats every check against the configuration and the data at run time.
- *Run-time failures (D39).* A listed collection that no longer exists fails the job with `chunks_unavailable` (`data.collection_keys`); a chunk no longer served fails it with `chunks_unavailable` (`data.chunk_ids`). Both are detected before any model call. `content_not_ready` does not apply, because submission already proved the chunks were served. A verifier reply still invalid after 2 repairs fails the whole job with `structured_output_invalid`: no item gets an error verdict, the job is not retried, and the usage of every attempt is reported (D12). `model_unavailable` after the gateway's retries is retried by the job runner (§6.7).
- *Verdict rules (D39).* The prompt shows the item's chunks as code-built source blocks labelled `S1..Sn` (chunk UUIDs never reach the model) and the claim in its own source block with the id `claim`; both are untrusted, and neither can open or close a block. `relied_on_chunk_ids` holds only the item's own chunks: labels the model was not shown are dropped, and the reply schema offers only the labels shown for that call. A `supported` verdict names at least one relied-on chunk; a reply that does not is invalid output (repaired, then `structured_output_invalid`), never silently changed to another verdict (enforced via a per-call reply model whose `relied_on_source_ids` is a `Literal` of the shown labels, plus a validator requiring at least one label when the verdict is `supported`). `reason` is cleaned: control and invisible format characters removed, UUIDs replaced with `[id]`, source labels replaced with "a source", reserved delimiters neutralized, whitespace collapsed, capped at 300 characters. `prompt_version` is the bundle ref of `core/grounding/prompts/manifest.yaml` (`grounding_check.v1`), pinned by a code constant; the verifier refuses to load on a mismatch, so a deployment never runs an unrecorded prompt.

**4. Similarity scores (sync).** `POST /v1/namespaces/{ns}/similarity/pairs` with `texts` (1 to `max_texts` [default 200], each at most `max_text_chars` [default 2000] characters, `max_total_chars` [default 100000] in total), optional `against` (non-empty when supplied, same per-list limits applied independently), `min_score` (required, finite `0.0` to `1.0`, no server default), and `max_pairs` (`>= 1`, default `200`, at most `max_pairs` [default 1000]). Limits live under `QUMIND_SIMILARITY__*` (D38; a deployment lowering `MAX_PAIRS` below 200 requires clients to pass an explicit `max_pairs` within the limit). When `against` is omitted or `null`, `texts` is compared with itself (`0 <= a < b < len(texts)`); when supplied, pairs are cross-set `(a, b)` with `a` indexing `texts` and `b` indexing `against`. Cosine similarity over the active embedding model; the response gives `embedding_model` and `pairs` of `{a, b, score}` (meeting `min_score`) sorted by `score` descending, tie-broken by `a` then `b`, capped at `max_pairs`. A single-text self-comparison (`against` omitted or `null` and `len(texts) == 1`) returns `pairs: []` without calling the embedder. Scores are not comparable across models, so the client owns and recalibrates its threshold. It reads no stored data, so it has no allow-list; it stores and logs no text or vectors. Records `usage_event` with `source = request` per embedding call (D36). Errors: `404 namespace_not_found`, `409 namespace_frozen`, `422 validation_error` (`data.reason` in `too_many_texts`, `text_too_long`, `total_too_large`, `max_pairs_too_large`, `input_schema_invalid`), `429 rate_limited`, `503 model_unavailable` with `Retry-After`.

**Client schema (D35, D41).** Root `type: object`. Allowed keywords: `type`, `properties`, `required`, `items`, `enum` (at most 50 strings or numbers by default), `const`, `minimum`, `maximum`, `minLength`, `maxLength` (at most 4000 by default), `minItems`, `maxItems` (at most 50 by default), `description` (at most 300 characters by default), `title` (at most 80 by default). Forbidden: `$ref`, `$defs`, `pattern`, `patternProperties`, `format`, `anyOf`, `oneOf`, `allOf`, `not`, `if`, `additionalProperties` other than `false`, and any unknown keyword. Qumind sets `additionalProperties: false` on every object. By default at most 16 KB, depth 5, 200 nodes. The numeric limits in this paragraph are deployment configuration (`QUMIND_GROUNDED_GENERATION_MAX_SCHEMA_*`, D41) with these defaults; a deployment that changes them documents this to its clients. The keyword lists and the property-name rule are fixed. Property names match `^[A-Za-z][A-Za-z0-9_]{0,63}$`. The schema sits inside the reserved envelope key `data`, next to Qumind's own `cited_source_ids`, so it cannot remove the citation requirement. `description` and `title` are prompt text: capped, control characters stripped, neutralized, and counted in the instruction budget.

**What model output is validated.** The envelope parses strictly (at most 2 repair retries, then the whole job fails with `structured_output_invalid`, not retried; D39, D42); each item is validated alone; `cited_source_ids` must be non-empty and every cited label must be among the task's shown short IDs (any unshown label rejects the item as `citation_outside_context`, D42); `topic_ids` and `document_keys` never come from the model; a verdict is an enum and a `reason` is sanitized and capped; output size is bounded per task. An item that fails is dropped and counted, never returned or fixed silently.

**Where it lives.** `core/retrieval` (chunk read by ID), new core modules `core/grounding` (verification, prompts in `core/grounding/prompts/`) and `core/similarity`, `core/llm` (schema and instruction validation, source and task block rendering), and the pipelines `grounded_generation` and `grounding_check`. Pipelines never import each other, so the verification routine used by both sits in `core/grounding`. The sync retrieval use case (block 1) lives in `core/jobs/retrievals.py`, because it composes the `PipelineContext` ports (collection resolution, scope, retrieval, chunk read) and `jobs` is the only core layer above `retrieval` (plan B24); `core/retrieval` cannot import those ports. The generic request-validation error (code `validation_error`, with `data.reason`) lives in `core/errors.py`, so every sync building block, including `core/similarity`, raises the same error (D38).

**What moves to the client.** Question, answer-key, difficulty, and explanation schemas; question prompts; the multiple-choice ambiguity rule; the dedup threshold; the regeneration loop and shortfall; answer normalization; distribution of work across groups and topics; and question-quality evals (D37).

### 6.9 Model gateway (`core/llm`)

- **Local models only (D5).** Interface: `generate_structured(schema, messages, role, recorder)`, `embed(texts, *, recorder)`, `rerank(query, texts)`. The `recorder` receives one usage report per attempt.
- **Two retry layers.** The gateway retries short transient failures within one call (timeouts, connection errors, 408, 429, 5xx; bounded attempts with capped exponential backoff), then raises `model_unavailable`. The job runner owns the client-visible attempts (§7): it retries a step only on `model_unavailable` (and lease loss), with a much longer backoff, never on a rejected request or a malformed response. Usage rows keep the two apart (`job_attempt` vs the per-call attempt).
- **Model-server auth.** Each role may set an optional `api_key`, sent per request as a Bearer token and never logged. In production, a configured role without a key logs a startup warning; it does not block startup.
- **Roles → models in config:** `generator`, `verifier`, `topic_extractor`, `embedder`, `reranker`. Changing a model is a config change. The embedder is a gateway role; there is no separate embeddings module.
- **Metering:** every call, including failed attempts and indexing calls, records a `usage_event` (§6.3). No call bypasses it. Token counts are server-measured only; a failed attempt records 0 tokens with `has_server_usage = false`, plus a separate `estimated_input_tokens` estimate. Reported cost uses measured tokens; the estimate is shown separately. The one call with no namespace to meter against is the embedding-dimension probe at worker startup (plan B3). It uses a log-only recorder that writes each usage report to the structured log and no `usage_event` row (confirmed by owner 2026-11-16, §9.8).
- **Serving:** one adapter for **OpenAI-compatible** servers (vLLM for production, Ollama for development; llama.cpp and LM Studio also work).
- **Structured output:** constrained (JSON-schema-guided) decoding where supported, Pydantic validation always, max 2 repair retries.
- **Verifier independence:** prefer a different model or family for `verifier` than for `generator`. Evals measure how many unsupported claims the verifier misses.
- **Multilingual:** evaluate every candidate model in every language the clients' content uses. **Indonesian is the first required language.**
- **Embedding model is long-lived:** changing it means re-embedding, which costs GPU time. The re-embed path isn't designed yet (§9.7).
- **Capacity:** concurrency is capped per role in config, queue depth is exposed as a metric, and per-client-app rate limits apply at the API.

### 6.10 Security

- API keys are random (≥ 32 bytes), stored hashed, shown once, and several can be active per client app for rotation. A non-secret `key_prefix` is kept for display.
- Webhook secrets are stored encrypted, because signing needs the original.
- **Provisioning is CLI-only** (D14). The operator creates client apps, creates, lists, and revokes API keys, and sets webhook URLs and secrets through the admin CLI, using the privileged database role. There is no admin API in v1; the public `/v1` API cannot create or change client apps or keys.
- Every request resolves `client_app → namespace` and sets the RLS context (§6.3). Another client app's namespace returns `404`, and so does a namespace being purged.
- Document text is **untrusted** in prompts (delimited, with an instruction to ignore instructions inside). Model output never determines IDs used for authorization.
- No end-user PII is required by any v1 API. Clients send opaque keys and content only.
- Local models mean document content never reaches a third-party AI provider.
- **Client-supplied generation input (D35).** The `instruction` and `schema` of `grounded_generation` are untrusted: validated, length-capped, delimiter-neutralized, and never part of a system prompt (§6.8). Qumind owns every system prompt. A chunk that is missing, in another namespace, outside the allow-list, or stale is reported identically, so IDs cannot be probed.
- **Outbound HTTP (SSRF, D30).** Every server-side request to a client-supplied URL (file fetch; webhook delivery reuses it) goes through one egress guard in core. HTTPS only, allowed ports only (443 by default), no userinfo, no proxies (environment proxy variables are ignored), no cookies, no auth headers, `Accept-Encoding: identity`. The guard resolves DNS inside the connect step, refuses the request if any resolved address is not public unicast, and connects to the validated IP literal, so a second lookup (DNS rebinding) can't change the target; TLS still verifies the original host name. The connected peer address is checked again. Redirects are followed by hand, at most 3 hops, each re-validated (HTTPS, port, host addresses). Responses are streamed with a hard byte cap and connect, read, and total deadlines. The full URL is never logged (it may carry a signature); logs carry the host only.
- The database engine hides bound parameters in exception and log text (`hide_parameters=True`), so a failed statement never carries chunk text, embeddings, or other document content into logs or error envelopes.

### 6.11 Evaluation (required before any client launch)

- `evals/` holds synthetic or cleared collections and labelled fixtures, **including Indonesian**: supported, unsupported, and insufficient claims, citation cases, and near-duplicate and distinct text pairs.
- Metrics: verifier precision and recall, citation validity rate, coverage evenness, similarity score sanity, latency, and tokens per job. Question-quality metrics belong to the client (D37).
- The smoke suite runs in CI against the fake model server, and on demand against real local models. Any prompt, model, chunking, or retrieval change reports before/after numbers.

### 6.12 Error envelope

`{code, message, system_message?, data?, server_time}`. `code` is stable snake_case; `message` is client-safe; `system_message` only when `QUMIND_ENV != production`.

HTTP statuses used by `/v1`: `400`, `401`, `404`, `409`, `413`, `415` (`unsupported_media_type`), `422`, `429` (`rate_limited`, with a `Retry-After` header; limits apply per client app), `500`, and `503` (`model_unavailable`, with a `Retry-After` header, on sync model-calling routes).

**Input limits and validation** (D19). Inputs are never truncated.
- `413`: the request body, an inline document, or a file is over its configured size.
- `422`: the request is well-formed, but a value breaks a schema rule or a configured value limit. On job submission the code is `invalid_job_input` (for example, more tasks than the configured maximum); on the sync building-block routes it is `validation_error` (D38). Both carry `data.reason`; a body or input that breaks the request schema has `reason: input_schema_invalid` (§6.7, §6.8).
- `400`: the request is malformed, for example a body that can't be parsed as JSON or broken multipart. FastAPI reports these as `422` by default, so the API maps them to `400` explicitly. The unversioned operational endpoints `/healthz` and `/readyz` sit outside `/v1`; `/readyz` returns `503` when the database, Redis, or a model server is unreachable.

### 6.13 Data lifecycle: freeze, purge, retention

**Freeze** (D10). `POST .../freeze` sets the namespace to `frozen`. All data is kept. Ingestion (collection and document upserts, deletes, file attachment) and indexing keep working. New jobs get `409 namespace_frozen`. Jobs accepted before the freeze run to completion and deliver their webhooks. `POST .../unfreeze` restores `active`.

**Purge** (D15). `DELETE /v1/namespaces/{ns}` returns `202` and purges asynchronously:
- The namespace moves to the internal `purging` status right away. `purging` never appears in any API response.
- From that moment every route under the namespace returns `404`, as if it didn't exist. The one exception is `PUT /v1/namespaces/{ns}` on the same key, which returns `409 namespace_purging` until the purge finishes, so a client can't recreate it halfway through. Once the purge finishes, the key is free and a `PUT` creates a new, empty namespace.
- New work is rejected (D17). Queued jobs are set to the internal `cancelled` status and never start. Pending webhook deliveries are dropped. No webhook is sent for cancelled work.
- Running jobs check the namespace status at step boundaries (§6.7). On `purging` they stop, are marked `cancelled`, and write no output.
- **Write fence.** Every job write runs in a transaction whose **first** statement is `SELECT status FROM namespace WHERE id = :ns FOR SHARE`. This covers job state, output, usage events, and webhook deliveries. If the row is gone, or its status is `purging`, the transaction aborts without writing. The one exception to "a call that cannot be metered fails" is the usage recorder: the model call has already happened and purge deletes the namespace's usage rows anyway, so it logs `usage_dropped_namespace_purging` and drops the row instead of raising. The one write allowed while `purging` is setting a job to `cancelled`. Ingestion and indexing writes, from API requests and worker tasks, use the same fence, so no namespaced row of any kind can land during a purge. Worker transactions set only `app.namespace_id`; the `namespace` policy admits that context to its own row, so the fence works there too (D24).
- **Wait.** Purge waits until no job in the namespace is `running`, bounded by each running attempt's lease (its start time plus the configured per-attempt job timeout, `QUMIND_JOB_TIMEOUT_S`). An attempt that outlives its lease can't write anything afterwards, because the fence rejects it.
- **Delete phase.** As the privileged role and with explicit `namespace_id` filters:
  1. One transaction takes `SELECT ... FOR UPDATE` on the namespace row, which waits for in-flight fenced transactions to commit and blocks new ones, then hard-deletes every namespaced row in foreign-key order. The namespace row stays, still `purging`.
  2. Every stored file under the namespace's storage prefix is deleted. This step is idempotent and retried.
  3. The namespace row is deleted, and the external key is free again.
  A crash at any point resumes from the namespace row, which is still `purging`. Other namespaces are untouched.

**Retention** (D11). Job `input` and `output` (including generated content), usage events, and webhook deliveries are kept until namespace purge. Usage events also survive document and collection deletes (D20). Original files are not discarded after indexing, and a file replaced as a document's content source is not discarded either (D21). Superseded inline content versions (D25) are kept the same way in Phase 1, pending the owner's decision (§9.5). They are kept until their document or collection is deleted (D18, §6.4 rule 10) or the namespace is purged. Phase 1 has no time-based expiry (TTL) job.

---

## 7. Failure Handling

| Failure | Behavior |
|---|---|
| Model server down or slow | Job retries with backoff (max 3); then `failed` with `model_unavailable` |
| Structured output invalid | Repair retry (max 2). Then the whole job is `failed` with `structured_output_invalid`, not retried, with usage for every attempt reported (D39, D42) |
| Model role needed by an installed pipeline not configured | The API and the worker refuse to start, naming the pipeline and the role (D40) |
| Generated item fails validation, citation, or verification | The item is rejected with a reason (`schema_invalid`, `uncited`, `citation_outside_context`, `unsupported`, `insufficient`) and never returned; the job still succeeds with `returned < requested` (D37, D42) |
| Chunk ID missing, other namespace, outside the allow-list, or stale | `422 invalid_job_input` (`chunk_not_found`) at submission, identical for all four cases; a chunk that goes stale, or a listed collection deleted, before the run fails the job with `chunks_unavailable` before any model call (D39) |
| Client schema or instruction not allowed | `422 invalid_job_input` (`schema_not_allowed` with a JSON path, or `instruction_invalid`); never echoes the text |
| Similarity request while the embedder is unavailable | `503 model_unavailable` with `Retry-After` |
| Webhook endpoint down | Delivery retries with backoff; the client can poll |
| Duplicate job request | Same `idempotency_key` in the same namespace with the same body → same job (`200`) |
| Idempotency key reused elsewhere | Different namespace or different body → `409 idempotency_key_conflict` |
| Invalid job input | `422 invalid_job_input` at submission; all targeted topics unknown at run time → `failed` with `invalid_job_input` |
| Content not indexed | `failed` with `content_not_ready` |
| Indexing fails | Document `failed` with `index_error`; the previously indexed version keeps serving; a later `PUT`, even with the same content, re-queues it (`reindex_queued`) |
| Too many chunks | Document `failed` with `index_error` code `too_many_chunks`; never truncated |
| Model server down during indexing | The index task retries (same attempt limit as jobs); on the final attempt the document is `failed` with `index_error` code `model_unavailable` (§6.5) |
| Model server rejects indexing auth or route (401/403/404) | Deployment fault: the task fails without retry or document write; the document stays `pending` and the sweeper re-enqueues it (§6.5, D28) |
| Repeated `PUT` while a version is queued or indexing | Coalesced: at most one queued or running index task per document version (D28) |
| File fetch target blocked (private, metadata, or other non-public address; disallowed port or scheme, also after a redirect) | No connection to the blocked address; document `failed` with `index_error` code `fetch_blocked`; not retried (D29, D30) |
| File fetch fails transiently (timeout, connection or DNS error, HTTP 408/429/5xx) | The fetch task retries (same attempt limit as jobs); on the final attempt the document is `failed` with `fetch_failed`; the previously indexed version keeps serving (D29) |
| Fetched file too large, wrong type, compressed, or empty | Streaming stops at the cap; document `failed` with `file_too_large`, `unsupported_media_type`, `fetch_failed` (`content_encoding`), or `empty_file`; never truncated (D19, D29) |
| Inline `PUT` or upload while a fetch is pending | The new source supersedes the fetch; the fetch task finds its row superseded and stores nothing (D26, D29) |
| Input over a limit | `413` for an oversized body, document, or file; `422` for a value over a limit (`invalid_job_input` on jobs); `400` for a malformed request |
| Stored-file delete fails after a document or collection delete | The `storage_deletion` outbox row stays; the worker retries with backoff |
| Frozen namespace | `409 namespace_frozen` for new jobs; accepted jobs finish; ingestion continues |
| Namespace being purged | `404` on every route; `PUT` of the same namespace key → `409 namespace_purging`; queued jobs cancelled, running jobs stop at the next step boundary, no webhooks; fenced writes abort |
| Rate limit exceeded | `429 rate_limited` with `Retry-After` |

---

## 8. Delivery Phases

1. **Phase 1, core:** client apps and keys, namespaces (incl. freeze/purge), ingestion (markdown/text/PDF), chunking, embeddings, topic extraction/merge/aliases, `full_scope` + `coverage` + `targeted` retrieval, jobs, webhooks, metering, CLI harness, fake model server, eval runner.
2. **Phase 2, building blocks (D33):** the retrieval route, grounded generation, grounding verification, similarity scores, and evals for the verifier (incl. Indonesian). Plan §6B.
3. **Later:** `similarity` retrieval + `doc_qa`, `summarize`, `extract`. Client integrations happen in client repos.

---

## 9. Open Decisions (owner)

1. **Final local models and hardware** for each role (Qwen-family is the current candidate), and where they're hosted. This includes the embedder and its vector dimension (plan O1).
2. **Quality thresholds.** Moved to the client for question and content quality (D37, plan O2 and O33). Qumind's own verifier precision and recall targets start at 95% with Indonesian within 2 points of English; final values wait for the model choice (item 1).
3. **PDF library licence:** Decided 2026-11-16 (owner): pypdfium2 (plan O3, B2). The stack line in §6.1 and the parse step in §6.5 now name it. Docling stays an optional later adapter.
4. **Fixture ownership:** who writes and clears the Indonesian grounding fixtures (plan O8, split by O33: the question golden set and audit are the client's).
5. **Retention of superseded inline content** (plan O12; a new item, not the former §9.5 closed by D21). D25 stores every inline content version as an object. Keep them like replaced files until document or collection delete or purge (the Phase 1 default, consistent with D11 and D21), or delete a superseded inline version once a newer source is current? Storage grows with every content edit under the default. `document_file.origin` lets either choice be built without a schema change.
6. **Index task for a source that isn't stored yet** (plan O13). Today a current source row that isn't `stored` (a fetch URL not yet fetched, §6.4 rule 4) fails the run with `source_unavailable`. Once fetch lands (plan P1-29, P1-30), should such a run be a no-op instead? The answer depends on whether `document.content_hash` is set before the fetch stores the bytes. Plan default: `content_hash` is set only when the fetched bytes are stored (consistent with D26), and the fetch task enqueues indexing. An index task that finds a pending current source is then a no-op, not a failure. **Resolved by D29 (confirmed by owner 2026-11-16):** a fetch request sets `document.content_hash` to `NULL` until its bytes are stored, so such an index task is a stale no-op through the existing hash check and never changes `status`.
7. **Changing the embedding model** (plan O14). A document whose `content_hash` is already indexed stays a no-op after the `embedder` model changes, but retrieval filters chunks on the active model, so that document silently drops out of retrieval. `database.md` already requires a re-embed migration for a model change; the mechanism isn't designed. Plan default: Phase 1 supports one embedding model per deployment, and changing it on a populated database is unsupported until a re-embed design lands. That design should include the already-indexed check comparing `embedding_model` as well as the hash, a re-queue of every document indexed under another model, and a worker-startup warning when such chunks exist. The design is needed before any production embedder change (see O1).
8. **Metering exception for the startup probe** (plan B3). The embedding-dimension probe at worker startup has no namespace, so it can't write a `usage_event`. Phase 1 logs its usage instead (§6.9). This is a second, narrow exception to "no call bypasses metering", after the purge exception (§6.13). Confirm, or require a control-plane usage ledger.

## 10. Left to the Builder

- Chunk sizes, topic-merge threshold, coverage minimum per group, retry/backoff values, timeouts (all tuned with evals).
- Queue library, PDF parser, HNSW parameters, object storage backend (local disk or S3-compatible).
- Deployment shape (API vs. worker scaling).

---

## Amendments applied 2026-11-15

Owner-approved amendments from `docs/plans/2026-11-15-phase-1-2-implementation.md` §4, plus the owner's P1-00 follow-up decisions D16–D20, their follow-up D21–D23, and D24, written into the sections above. All of them change the unreleased v1 draft, so none is breaking.

| # | Change | Sections |
|---|---|---|
| A1 | `client_app` and `api_key` are control-plane tables without `namespace_id`; `namespace` has RLS on `client_app_id` (widened by D24) | §6.3 |
| A2 | Webhook secret stored encrypted; `api_key.key_prefix` | §6.3, §6.10 |
| A3 | `document.indexed_content_hash`, `document.index_error`; `chunk.collection_id`, `chunk.content_hash` | §6.3, §6.5 |
| A4 | `usage_event.job_id` nullable, plus `document_id`, with exactly one set; indexing calls are metered (CHECK reworked by D20) | §6.3, §6.5, §6.9 |
| A5 | Webhook v1 payload, signature header format, at-least-once delivery with `delivery_id` | §6.7 |
| A6 | Idempotency: same namespace → `200`; other namespace or different body → `409 idempotency_key_conflict` | §6.3, §6.7, §7 |
| A7 | Optional pipeline `prevalidate` at submission → `422 invalid_job_input` | §6.7 |
| A8 | `415 unsupported_media_type`, `429 rate_limited` + `Retry-After`, `503` on `/readyz` | §6.4, §6.12, §7 |
| A9 | `PUT document` returns `200 {document_key, status, outcome}` | §6.4 |
| A10 | Content comes from inline `content` or exactly one file | §6.4 |
| A11 | Assessment `difficulty` enum and per-question field; single `{{blank}}`; answer normalization; `path_prefix` per collection; `question_count` max. **Superseded by D33 (2026-11-19): moves to the client; `path_prefix` per collection stays in §6.6 and §6.8** | §6.8 |
| A12 | Orphaned topics hidden; unknown targeted topics dropped, all-unknown fails | §6.4, §6.6, §7 |
| A13 | `coverage` overflow: represent what fits, rotate, report `uncovered_group_keys` | §6.6 |
| A14 | No `core/embeddings` module; the embedder lives in `core/llm` | §5, §6.1, §6.9 |
| D16 | `PUT document` re-queues a failed or not-yet-indexed document; new outcome `reindex_queued`; outcome precedence; serialized, idempotent indexing runs | §3, §6.4, §6.5, §7 |
| D17 | Purge: internal job status `cancelled`, step-boundary checks, namespace write fence (`FOR SHARE` / `FOR UPDATE`), lease-bounded wait, three-step delete phase, no webhooks for cancelled jobs | §3, §6.3, §6.7, §6.13, §7 |
| D18 | Document and collection deletes remove stored files through the `storage_deletion` outbox; ID-based storage key layout; D11 file retention clarified | §3, §6.3, §6.4, §6.13, §7, §9 |
| D19 | Input-limit status mapping: `413` oversized, `422` value limits, `400` malformed; chunk limit fails indexing with `too_many_chunks` | §3, §6.4, §6.5, §6.12, §7 |
| D20 | `usage_event.source` (`job` \| `indexing`) drives the CHECK; `document_key` snapshot; `document_id` without a foreign key | §3, §6.3, §6.13 |
| D21 | Replaced files are kept (until document or collection delete, or purge); open item §9.5 closed | §3, §6.4, §6.13, §9 |
| D22 | `usage_event.collection_key` snapshot on indexing rows; CHECK requires it for `source = indexing` | §3, §6.3 |
| D23 | Pipeline-specific limits live in the pipeline's settings class, not in core config (originally `max_question_count`; reworded 2026-11-19 by D33) | §3, §6.8 |
| D24 | `namespace` RLS policy also admits `id = app.namespace_id`, so namespace-only contexts (workers, sweeper items) can see and fence on their own namespace row | §3, §6.3, §6.13 |
| D25 | Inline content stored as an immutable `document_file` object (`origin = inline`); optional `content_type`; `source_unavailable` index error; swap re-check (architect, 2026-11-16, owner confirmed 2026-11-16) | §3, §6.3, §6.4, §6.5, §6.13, §9 |
| D26 | `document_file.superseded_at` marks replaced sources; partial unique index for one current source per document (architect, 2026-11-16, owner confirmed 2026-11-16) | §3, §6.3, §6.4 |
| D27 | Omitted `PUT` fields unchanged; explicit `null` clears `title`; explicit `null` on `content`, `path`, `metadata` is `422` (architect, 2026-11-16, owner confirmed 2026-11-16) | §3, §6.4 |
| D28 | Index tasks deduplicated at enqueue by job ID `index:{document_id}:{content_hash}`; only the swap is serialized (chunks inserted inside the swap, so a losing run writes nothing); sweeper re-enqueues stale `pending` documents; indexing failure classification; `hide_parameters` security note; startup-probe metering exception and open items §9.6–§9.8 (architect, 2026-11-16, P1-27 review; **confirmed by owner 2026-11-16**) | §3, §6.3, §6.5, §6.9, §6.10, §7, §9 |
| D29 | Fetch sources: `POST .../files/fetch` with `{url}`; pending `document_file` row is the current source with `content_hash`, `size_bytes`, `mime_type` NULL and `source_url` set; `document.content_hash` NULL until stored (resolves O13); outcome `fetch_queued`; `failed` file status; fetch failure `index_error` codes; D16 re-queue covers fetches (architect, 2026-11-16, P1-30 design; **confirmed by owner 2026-11-16**) | §3, §6.3, §6.4, §6.5, §7, §9 |
| D30 | Egress guard: HTTPS and port allow-list, resolve-then-connect with IP pinning, public-unicast-only addresses, re-validated redirects, streamed byte cap, deadlines, no proxies or credentials (architect, 2026-11-16, P1-30 design; **confirmed by owner 2026-11-16**) | §3, §6.10, §7 |
| D33 | Option B: no `assessment` pipeline in Qumind; four generic building blocks; no education or product terms anywhere in `qumind/` (architect, owner approved 2026-11-19, plan O25) | §1, §2, §3, §5, §6.1, §6.8, §8 |
| D34 | Retrieval and similarity are sync routes; generation and verification are built-in pipelines through the jobs API; frozen-namespace rules (owner, 2026-11-19) | §3, §6.6, §6.7, §6.8 |
| D35 | Qumind owns all system prompts; client supplies only a validated instruction and a restricted schema; provenance derived by Qumind (owner, 2026-11-19) | §3, §6.8, §6.10, §7 |
| D36 | `usage_event.source = request` for sync model calls (owner, 2026-11-19, plan O27) | §3, §6.3, §6.8 |
| D37 | Quality guarantee boundary: schema, citation, provenance, verifier verdicts; batch judgement and content-quality thresholds are the client's (owner, 2026-11-19) | §3, §6.8, §6.11, §7, §9 |
| D38 | Retrieval route limits (core config `QUMIND_RETRIEVAL__*`), `token_budget` default, the sync `422 validation_error` reason list incl. `input_schema_invalid`, `text` absent unless requested, served-version retry, no `503 not_ready`, use-case placement in `core/jobs`, generic `validation_error` in `core/errors.py`; job-path reasons `input_schema_invalid` and `collection_keys_empty` (owner, 2026-11-19, plan O42) | §3, §6.6, §6.7, §6.8, §6.12 |
| D39 | `grounding_check` submission reasons and limits (`QUMIND_GROUNDING_CHECK_*`), run-time `chunks_unavailable` for a deleted collection or stale chunk, unrepairable verifier reply fails the job with `structured_output_invalid`, verdict rules (`supported` names at least one relied-on chunk), `reason` cleaning, pinned `prompt_version` bundle (architect, owner approved 2026-11-19, plan O43) | §3, §6.8, §7 |
| D40 | Pipeline registrations declare `required_roles`; the API and the worker refuse to start when an installed pipeline's role is not configured (architect, owner approved 2026-11-19, plan O44; implemented in plan P2B-10) | §3, §6.7, §7 |
| D41 | `grounded_generation` prevalidate order and reasons (incl. `too_many_collection_keys`, two forms of `count_too_large`), instruction budget shared with schema prompt text, context budget with the B6 margin, configurable limits incl. client schema limits (defaults = D35 values), output rules (`returned <= requested` via `maxItems: count`, no `excess` reason, zero-based `index`, non-empty `document_keys`, `prompt_version` covers verification), sizing rule (architect, owner approved 2026-11-19, plan O45, O46) | §3, §6.8 |
| D42 | `grounded_generation` run and verification contract: strict envelope (unrepairable generator or inline verifier reply fails the whole job with `structured_output_invalid`, not retried, matching D39), screening order (`schema_invalid` → `uncited` → `citation_outside_context` rejecting mixed citations with any unshown label → inline verification mapping `unsupported` → `unsupported` and `insufficient` → `insufficient`), five locked `RejectionReason` values, deterministic ordering, pinned `grounded_generation.v1` bundle including `grounding_check.v1`, run-time settings and double-counted schema sizing rule, `document_keys` multi-collection note, single-claim verification + workaround note (owner, 2026-11-19, plan O47) | §3, §6.8, §7 |

Owner decisions recorded the same day as D10–D15 (§3): plan O4 (freeze), O5 (retention), O6 (usage reporting), O7 (rates are config), O10 (CLI-only provisioning), O11 (async purge). D16–D20 are the owner's answers to the open items raised during P1-00. On 2026-11-15 the owner also confirmed the architect's reading of D16–D20 as written above: the outcome precedence order; a metadata-only `PUT` on a failed document re-queues it; `reindex_queued` resets `status` to `pending` and clears `index_error`; `outcome` is an extensible enum; the `FOR SHARE` write fence covers ingestion and indexing writes from the API and the worker; setting `cancelled` is the only write allowed while `purging`; the lease is the attempt's start plus `QUMIND_JOB_TIMEOUT_S`; the purge delete order; the app role's `UPDATE` on `namespace`; one outbox row per deleted document or collection, with `collection_id` in the storage key layout; the `400`/`422` split overriding FastAPI's default; `too_many_chunks`; and the CHECK also requiring `job_attempt` and `document_key`. D21 closes the replaced-file open item, D22 adds `collection_key`, and D23 keeps assessment settings out of core config. D24 (owner, 2026-11-15) widens the `namespace` RLS policy so the D17 write fence works in worker context, where only `app.namespace_id` is set. Plan O1, O2, O3, O8, O9 remain open.

How D16–D24 would be classified after v1 is released:
- **D16:** a new value in a response enum. To keep this kind of change non-breaking, `/v1` documents `outcome` as an extensible enum that clients must tolerate.
- **D17:** semantics, defined now. Clients get no webhook for jobs in a purged namespace.
- **D18:** semantics, defined now.
- **D19:** error-contract semantics, defined now. It aligns the rules with §6.4 and §6.8, which already used `413` and `422`.
- **D20:** internal. It is an additive usage-event schema change, and no route exposes the table.
- **D21:** internal. Storage retention only; no route or payload changes.
- **D22:** internal, like D20.
- **D23:** internal. Only where the setting lives changes; the `422 invalid_job_input` behaviour and the default of 50 are unchanged.
- **D24:** internal. A database policy change only; no route, payload, or status code changes.

How D25–D27 would be classified after v1 is released (all land before release, so none is breaking now):
- **D25:** storage is internal. The optional `content_type` input is non-breaking. `source_unavailable` is a new `index_error.code` value, non-breaking because the code is documented as extensible.
- **D26:** internal. A schema change only; no route or payload changes.
- **D27:** semantics, defined now. Changing what `null` means after release would be breaking, which is why it is fixed before `/v1` ships.

How D28 would be classified after v1 is released (it lands before release, so it isn't breaking now): **internal.** Queue job IDs, the sweeper, and the swap's internals aren't part of any route or payload. `PUT` still returns the same `outcome` values, including `reindex_queued` for a coalesced re-queue. `model_unavailable`, `model_request_rejected`, `model_response_invalid`, and `embedding_not_finite` become new `index_error.code` values, non-breaking because the code is documented as extensible.

How D29 and D30 would be classified after v1 is released (they land before release, so neither is breaking now): **D29** adds a route and the `fetch_queued` value to the extensible `outcome` enum, and adds `fetch_blocked` and `fetch_failed` to the extensible `index_error.code`; all non-breaking. Setting `content_hash` to `NULL` while a fetch is pending is internal (no route exposes `content_hash`). **D30** is internal security behavior; tightening it later (for example a host allow-list) would be a semantic change to the fetch route and should be decided before release (plan O20).

How D33 to D37 would be classified after v1 is released (they land before release, so none is breaking now): **D33** removes a never-released pipeline (nothing to break). **D34** adds two routes and two built-in pipeline names, all additive; the sync routes are non-breaking additions and `strategy` is documented as extensible (`similarity` can be added later). **D35** is a contract on client input: the allowed and forbidden schema keywords and the property-name rule are fixed now, because changing them after release would be a semantic change; its numeric limits are deployment configuration with documented defaults (amended by D41), and changing a deployment's values is that deployment's documented choice, not a change to `/v1`; new `reason` values are additive. **D36** is internal (an additive ledger change; no route exposes the table). **D37** is documentation of a guarantee boundary; raising Qumind's guarantees later is non-breaking.

How D38 would be classified after v1 is released (it lands before release, so it isn't breaking now): the limits, the reason list, `text` being absent rather than `null`, and the omitted-`token_budget` default are contract semantics, fixed before `/v1` ships; lowering a limit or changing the budget default later would be breaking, raising a limit is non-breaking. New `reason` values (on `validation_error` and `invalid_job_input`) are additive because `reason` is documented as extensible. Dropping a chunk whose version changed mid-request narrows no guarantee (a stale chunk ID was already "not found"). Code placement (`core/jobs/retrievals.py`, `core/errors.py`) and the configuration names are internal.

How D39 and D40 would be classified after v1 is released (they land before release, so neither is breaking now): **D39** fixes `grounding_check` contract semantics before `/v1` ships. New `reason` values are additive; lowering a limit later would be breaking, raising one is not. Failing the whole job on an unrepairable verifier reply is deliberate: switching later to a per-item error verdict would add a value to the `verdict` enum or change an output field's type, which is breaking, so it is fixed now. Requiring at least one relied-on chunk for `supported` narrows what can be returned and strengthens the guarantee (non-breaking). A new `prompt_version` value is non-breaking (O34: clients cannot pin it). **D40** is internal deployment behaviour: no route, payload, or status code changes; it only stops a misconfigured deployment from starting.

How D41 would be classified after v1 is released (it lands before release, so it isn't breaking now): new `reason` values and `data` keys are additive. Lowering a default limit later is breaking, raising one is not; a deployment that sets its own values (including the client schema limits) documents them to its clients. The check order and "first failure only" are documented semantics. `returned <= requested` and a non-empty `document_keys` narrow what can be returned (non-breaking). Bounding extra items through the reply format, with no `excess` rejection reason, is **locked at release**: adding a `reason` value to the output's `rejected[]` later would be breaking for clients that match it exhaustively.

How D42 would be classified after v1 is released (it lands before release, so it isn't breaking now): rejecting any item with a mixed citation (`citation_outside_context`) fixes citation semantics before release (switching between silent stripping and rejection after release would be a semantic change, hence breaking). Splitting `unsupported` and `insufficient` into two `RejectionReason` values is **locked at release**, because adding or splitting values in `rejected[].reason` after `/v1` ships would be breaking for clients that match it exhaustively. Failing the whole job on an unrepairable generator or inline verifier reply (`structured_output_invalid`, not retried) matches D39 and is fixed before release. Deterministic output ordering and the pinned `prompt_version` bundle including `grounding_check.v1` are non-breaking / internal (O34: clients cannot pin `prompt_version`). Adding `documents: [{collection_key, document_key}]` or optional `verification_fields` later would be additive and non-breaking.

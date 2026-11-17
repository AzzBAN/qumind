# Qumind Phase 1 + Phase 2 Implementation Plan

> Status: **Approved for execution; see the Progress section below.** 2026-11-15: owner approved §4 A1–A14 and the §3 defaults for O4, O5, O6, O7, O10, O11 (written into the spec by P1-00 as D10–D15). 2026-11-15 follow-up: owner decided the P1-00 open items, written into the spec as D16–D20 (re-index on `PUT`, purge vs in-flight jobs, file deletion on document and collection delete, input-limit status codes, `usage_event` ledger); the affected tasks below are updated. 2026-11-15 second follow-up: owner confirmed the architect's reading of D16–D20 as written in the spec, and approved D21 (replaced files kept; spec §9.5 closed), D22 (`usage_event.collection_key` snapshot), and D23 (`max_question_count` lives in assessment pipeline config, not core config). 2026-11-15 third follow-up: owner chose D24 (the `namespace` RLS policy also admits `id = app.namespace_id`, so the D17 write fence works in worker context); B15, B16, P1-08, and P1-10 are updated. O1, O2, O3, O8, O9 remain open. 2026-11-16: architect resolved two M1.4 design questions as spec D25–D27 (inline content stored as a `document_file` object; `superseded_at` marks the current source; omitted vs `null` on `PUT`), **confirmed by owner 2026-11-16**; adds P1-20a and P1-21a, updates B10, P1-27, P1-28, P1-29, and opens O12. 2026-11-16 (P1-27 review): architect recorded spec D28 (index tasks deduplicated at enqueue; only the swap is serialized), **confirmed by owner 2026-11-16** (with the B3 startup-probe metering exception and the O13 and O14 defaults); updates B3, B16, B17, P1-27, P1-28, P1-38, P1-41, and opens O13 and O14. 2026-11-16 (P1-30 design): architect recorded spec D29 (fetch sources) and D30 (egress guard), **confirmed by owner 2026-11-16**; splits P1-30 into P1-30a to P1-30f, renumbers the topic and job migrations to 0007 and 0008, adds core module `net` to B24, updates P1-38, P1-41, P1-43, and opens O15 to O21.
> Source of truth: `docs/specs/2026-11-15-qumind-engine-design.md` (the spec). Rules: `CLAUDE.md`, `.claude/rules/**`.
> Author: `qumind-architect`. Date: 2026-11-15.

## Progress (updated 2026-11-17)

| Milestone | Tasks | State |
|---|---|---|
| M1.1 Foundation | P1-00 to P1-05 | Done. Pushed on `feat/scaffold` (PR #1, CI green). |
| M1.2 Database and control plane | P1-06 to P1-13 | **Done** (namespace routes, OpenAPI snapshot, `qumind-api` entry point, admin CLI). Pushed on `feat/scaffold` (PR #3). |
| M1.3 Gateway and metering | P1-14 to P1-19 | **Done** (fakes, gateway, `usage_event` ledger, structured output with repair, prompt loader, metering service). Pushed on `feat/scaffold` (PR #3). |
| M1.4 Documents and ingestion | P1-20 to P1-30 | **Done.** P1-20 to P1-29 (with P1-20a, P1-21a) committed on `feat/scaffold`, pushed (PR #3). P1-27 (indexing orchestrator) is committed too (review findings recorded below, D28). P1-28 and P1-29 are committed. P1-30a (`1eb7ea6`), P1-30b (`f906fb4`, plus the `chore` comment fix `e3600d3`) and P1-30c (`debde93`) are committed, QA passed, and the P1-30c security review approved it with conditions, all applied (see *P1-30b and P1-30c results* below). P1-30d (`d3e6096`), P1-30e (`24eab9b`, follow-ups `a6cb93a`) and P1-30f (`bc396e2`) are committed too, so **M1.4 is done** (QA passed on each; architect approved P1-30e with conditions, none blocking; see *P1-30d to P1-30f results* below). Next: M1.5 (P1-31, migration 0007). |
| M1.5 Topics | P1-31 to P1-34 | **Done.** P1-31 (`b9ec06e`, migration 0007), P1-32 (`7e87cec`), P1-33 (`54df65d`) and P1-34 (`874686c`) are committed on `feat/scaffold`, pushed (PR #3). Follow-up commits `d2a79b5` (ruff I001 import sort) and `f78bb1b` (synthetic eval corpus). Next: M1.6 (P1-35). |
| M1.6 Retrieval | P1-35 to P1-37 | **Done.** P1-35 (`007b620`, `full_scope`), P1-37 (`f0d30bf`, `targeted`) and P1-36 (`3c3c7b7`, `coverage` and planner) are committed on `feat/scaffold`, pushed (PR #3). **P1-35 results:** `qumind/core/retrieval/{schemas,repo,full_scope,budget,errors}.py`; 11 unit and 17 integration tests added (QA: ruff, mypy, 1216 unit and 530 integration tests green, combined coverage 97.8%). `RetrievalScope` and `TokenBudget` are inputs; `full_scope` raises `ScopeTooLarge` (checked on stored `token_count` totals before any text loads) for the P1-36 planner to catch. Ties on path order break by document external key (the plan names only `sort_order` then ordinal). Next: P1-36, P1-37. **P1-36 and P1-37 results:** QA green at P1-36 (ruff, mypy, 1237 unit and 564 integration tests, combined coverage 97.84%). P1-36 EVAL step skipped (runner is P1-47). Open for owner: tuning values (`min_group_tokens=1000`, `chunks_per_topic=8`, `max_distance=0.5`, `ef_search`, `max_scan_tuples`) are code defaults, not `QUMIND_` config (B19); coverage groups merge by top-level path key across collections; coverage metadata does not return selected topic IDs for `recent_topic_ids`; P1-37 code was written before tests. Next: M1.7 (P1-38). |
| M1.7 Jobs | P1-38 to P1-45 | **Done.** Committed and pushed on `feat/scaffold` (`f8616e1` migrations 0008/0009, `0f35ed6` code and tests). **P1-38 to P1-41:** (QA green: ruff, mypy, 1365 unit and 671 integration tests, combined coverage 97.27%). P1-38: migration 0008, five sweeper functions owned by `qumind_sweeper` (D31, owner-confirmed 2026-11-17), `sweep_stale_queued_jobs` also returns `running` jobs past the lease. P1-39: registry and `PipelineContext`. P1-40: `JobService` with an attempt fence (`expected_attempts`). P1-41: arq queue, worker, `JobRunner`, sweeper; **redis pin relaxed to `>=5,<6` because arq 0.28 requires it (ruling, 2026-11-17)**; C2 to C5 done; exponential retry backoff; all tasks `keep_result=0` except the sweep cron. `deliver_webhook` and `purge_namespace` are stubs for P1-43 and P1-44. Open for owner: `pending_fetch_expire_s` default (2 days); whether `storage_failed` stays a client-visible `data.reason`; spec text for job error codes `job_timeout`, `attempts_exhausted`, `internal_error`, `job_lease_lost` and the real `FetchReason` values (spec §6.4 and §7 have drifted). **P1-42 to P1-45:** P1-42 job routes (`qumind/api/v1/jobs.py`: `POST` `202`, or `200` for a duplicate; `GET` with the usage report; OpenAPI snapshot updated). P1-43 webhooks (`qumind/core/jobs/webhook_*.py`, `webhooks.py`; committed payload schema `docs/webhooks/v1.json`; delivery through its own egress policy, HTTPS and public addresses only in every environment). P1-44 purge (migration 0009, a `namespace_purge_delete` policy for `qumind_owner`; `qumind/core/tenancy/purge.py`; `DELETE /v1/namespaces/{ns}` returns `202` with no body). P1-45 rate limit (`qumind/api/ratelimit.py`; `429` with `Retry-After` on every `/v1` route; fails open when Redis errors). |
| M1.8 Harness, evals, operations | P1-46 to P1-50 | **Done.** Committed and pushed on `feat/scaffold` (`8896bbc` Docker/CI, `0f35ed6` code and tests, `4a84f01` CI test fix; GitHub CI green on all five jobs). P1-46 CLI harness (`qumind/cli/{harness,inline_queue}.py`, `samples/`). P1-47 retrieval eval suite (`evals/retrieval*.py`, `evals/thresholds/`, synthetic `en` and `id` retrieval data, baselines). P1-48 `Dockerfile`, compose `migrate`, `api`, `worker`, `admin` services, CI jobs (integration with combined coverage, migrations up/down/up, OpenAPI and webhook snapshots, eval smoke, image build). P1-49 OpenTelemetry (off unless `QUMIND_OTLP_ENDPOINT` is set). P1-50 `tests/integration/test_e2e_phase1.py`. Phase 1 exit review (architect, 2026-11-17): accepted with changes; no Critical findings, no isolation leaks. Applied: Redis client and rate-limit timeouts (I2), `409 namespace_purging` documented on the fetch route (I3), `instrument_fastapi` moved to `qumind/api/tracing.py`, `build_runtime` moved to `qumind/core/runtime.py` plus an adapter-isolation architecture rule, `core/config.py` split into a package, public `tests/support/postgres.py`, worker lifecycle tests, `time-machine<4`, ops doc. Final numbers: 1666 unit and 789 integration tests, combined coverage 97.47%. **Still open (owner):** spec text for D32 (purge mechanics), §6.13, §6.10, §6.7 and §7 and the D31 amendment rows (drafts are with the architect report, not applied); `unknown_pipeline` 404 vs 422 and the job error codes; owner credentials in the purge worker before production (I1, a dedicated purge role); very large namespace purge exceeding `task_timeout_s` (I5, batching or a documented limit); lease includes the grace period. **Phase 2 prerequisites (architect design needed):** collection key to id port, active embedding model in `PipelineContext`, shared pipeline settings base (D23), cheap topic-id prevalidation (I6). Next: Phase 2 (P2-01 onward), not started |

Verified at P1-11: GATE green (144 unit tests); integration 68 passed; combined coverage 94%. The real DB, Redis, and model-server readiness probes in `qumind/api/health.py` have no tests against live services yet.

Decisions recorded while building M1.2:
- API error codes: `malformed_request` (400), `validation_error` (422), `payload_too_large` (413), `not_ready` (503), `internal_error` (500). Bare Starlette errors map to `not_found`, `method_not_allowed`, `unsupported_media_type`, and `rate_limited`. Owner confirmed these names.
- `qumind/api/health.py` was added beyond the P1-11 file list. `build_app()` is the production wiring. `uvicorn` and the `qumind-api` entry point are not wired yet.
- Per-route `responses=` for 401, 413, 503 land with the routes in P1-12.

- External keys (namespace now; collection and document later) share one constrained type, `qumind/api/v1/keys.py`: `^[A-Za-z0-9][A-Za-z0-9._:~-]{0,254}$`, case-sensitive. Owner chose this on 2026-11-16.
- `PUT /v1/namespaces/{ns}` always returns 200 with no body. A purging namespace is `404` on freeze and unfreeze, and `409 namespace_purging` on `PUT`.

- Admin CLI: `set-webhook` generates and prints a new signing secret each run (re-running rotates it); client apps are referenced by UUID only. The webhook URL check only requires http(s) and a host, so it accepts localhost and private addresses. The webhook sender (M1.7) must re-validate and resolve the URL at send time (SSRF and DNS-rebinding guard), and production should require https.
- Verified at P1-13: 173 unit tests, 97 integration tests, 94.7% combined coverage.

M1.3 findings to carry forward:
- **P1-44 needs a new migration:** `namespace` has FORCE RLS and no `DELETE` policy (0002 defines only select, insert, update), so the owner's `DELETE FROM namespace` removes 0 rows without raising. Add a `DELETE` policy for the privileged purge path (architect to design it) before the purge task. Found by the P1-17 integration test, which uses a temporary in-transaction policy to prove the FK check.
- **Convention (architect, P1-17):** every namespaced table uses `namespace_id` FK `ON DELETE RESTRICT`; purge deletes rows explicitly first, as the owner with `app.namespace_id` set (FORCE RLS applies to the owner too), so the final namespace delete is an invariant check. `usage_event.job_id -> job.id` in 0008/P1-38 (renumbered from 0007 by P1-30b) stays RESTRICT.
- **Owner decisions 2026-11-16 (P1-15):** failed attempts record 0 measured tokens plus a separate `estimated_input_tokens` (gateway heuristic now; B6 `TokenCounter` plugs in later); reported cost uses measured tokens only. Model-server `api_key` is optional per role; production logs a startup warning when a configured role has none.
- **Architect decisions (P1-15):** cost rates are `input_cost_micros_per_1m_tokens` / `output_cost_micros_per_1m_tokens` (`None` = not configured, 0 = free); P1-18 rounds once per event: `(in*in_rate + out*out_rate + 500_000) // 1_000_000`. Gateway retries blips; P1-41 job retries only `model_unavailable` (never rejected or malformed), and must size the lease for worst-case gateway retries. The HTTP pool size is derived from the sum of per-role `max_concurrency` (per process). Migration 0003 was amended before merge with `outcome`, `has_server_usage`, `estimated_input_tokens`.
- **P1-18:** record usage in its own short fenced transaction, not the step transaction, so a rolled-back step doesn't erase usage rows of failed calls. The app role has SELECT and INSERT only on `usage_event`; the repo exposes no update or delete. Do not cast summed tokens back to int4.

M1.4 design decisions (architect, 2026-11-16; spec D25–D27, confirmed by owner 2026-11-16; O12 keeps the plan default):
- **Inline content storage (D25).** The `document` table has no content column. Inline `content` is written by `DocumentService` (not the API layer) through the `FileStore` as a `document_file` row with `origin = inline`, under the document's prefix, only when the content hash changes. Rejected: a `document.content` column (up to `max_document_bytes` per row on every document read, a second read path for indexing, and no original kept when inline content is replaced), and content carried only in the queue message (Redis isn't the source of truth, so the sweeper couldn't re-enqueue).
- **Current source (D26).** `document_file.superseded_at` (`NULL` = current) with a partial unique index. Rejected: a new `status` value (mixes the fetch lifecycle `pending|stored` with currency; a pending fetch can be current) and an `is_current` boolean (same index, but records nothing about when the row was replaced).
- **Migration.** Amend 0004 in place, in its own `fix(db)` commit. `database.md` forbids editing **merged** migrations only; 0004 (`91b14f0`) is unpushed and unmerged, and 0003 was amended before merge the same way. A new 0005 would renumber the chunk migration (P1-25) and every later reference. Anyone who applied 0004 locally runs `alembic downgrade 0003` first.
- **Failure between file write and commit.** Write order inside the fenced transaction: lock the document row, write the object (atomic temp-file rename), supersede the old row, insert the new row; the caller's unit of work commits. A failed write raises and rolls everything back. A failed insert or commit after the write leaves one unreferenced object under the document's prefix; it is never read (reads only follow rows) and is removed by the document or collection prefix delete, or purge. No compensating delete and no orphan sweeper in Phase 1.
- **`PUT` field semantics (D27).** Omitted = unchanged (confirmed). Pushed back on "title can't be cleared": an explicit `"title": null` clears it (detected with `model_fields_set`), because changing what `null` means after `/v1` ships would be breaking. Explicit `null` for `content`, `path`, `metadata` is `422`.
- **P1-30 heads-up.** Fetch URLs will need a place for the URL and a nullable `content_hash`/`size_bytes` while `pending`. 0004 doesn't have them; P1-30 designs that (new migration), and the D26 rule already allows a `pending` row to be current. **Designed 2026-11-16:** see *P1-30 design decisions* below and tasks P1-30a to P1-30f.

P1-27 review decisions (architect, 2026-11-16; spec D28, **confirmed by owner 2026-11-16**; O13 and O14 keep plan defaults, confirmed):
- **Serialization scope (D28).** The per-document advisory lock is transaction-scoped, and P1-27 holds no transaction across file reads or model calls, so the lock serializes only the plan read and the swap. Parallel runs for one version overlap in the build phase: in review, 4 concurrent runs made 4 embed calls. Correctness holds, because the swap re-checks `content_hash` and `indexed_content_hash` under the document row `FOR UPDATE` and the loser writes nothing. The cost is duplicate embedding, and a client retrying a `PUT` on a `pending` document gets `reindex_queued` (D16) and would enqueue another full run each time.
- **Chosen: (b) dedup at enqueue.** The index task's job ID is `index:{document_id}:{content_hash}`; the queue drops an enqueue whose ID is queued or running. Rationale: it removes the duplicate at its source (the enqueue), costs no schema change and no extra write per run, and reuses the queue's native unique-ID support (arq `_job_id`). Coalescing is exactly right for a re-queue: a duplicate of a queued or running version has nothing new to do. The swap stays the correctness guarantee, so a dedup miss (a Redis flush, say) costs GPU time and never correctness. **Fallback (a)**, a lease (`document.indexing_hash` + `indexing_lease_until`, claimed in the plan transaction), only if measured duplicate cost matters. It needs a migration, a lease length sized like the job lease, and expiry handling.
- **Two conditions on (b), found while confirming it.** (1) arq also refuses an enqueue while a *retained result* exists for the ID (default `keep_result` is 3600 s, for failures too). Without a fix, a D16 re-queue after a failed run would be dropped for an hour and the document would stay `pending`. The index task must therefore keep no result (`keep_result=0`), and P1-41 must confirm this against current arq docs. (2) A small window remains: the run's failure has committed, but the queue hasn't released the ID yet, so a re-queue in that window is dropped. An enqueue lost after commit leaves the same symptom. The sweeper therefore re-enqueues documents left `pending` past a configured age (P1-38 function, P1-41 sweep); dedup makes that safe and cheap.
- **Swap wording (B17, spec §6.3, §6.5).** Chunks are inserted inside the swap transaction, not before it. A run that loses to a newer `PUT` writes nothing; it doesn't "delete its chunks". The swap holds the document row lock during the bulk insert (up to `max_chunks_per_document` rows); accepted.
- **Failure classification (P1-27 fix in progress; spec §6.5, §7).** `index_document` gains `is_final_attempt: bool = True`. `ModelUnavailable` propagates for queue retry until the final attempt, then parks the document `failed` with `model_unavailable`. `ModelResponseInvalid`, `NonFiniteEmbedding`, parse errors, `TooManyChunks`, and `SourceUnavailable` park immediately. `ModelRequestRejected` parks for 400, 413, and 422, and propagates for 401, 403, and 404 (deployment fault). `NamespacePurging` is terminal and never retried. This matches the M1.3 rule "P1-41 job retries only `model_unavailable`".
- **M3 (fixed in code).** `hide_parameters=True` on the engine (`qumind/core/db/engine.py`), so SQL exception strings never carry chunk text (spec §6.10).
- **B3 startup check.** The embedding-dimension probe at worker startup has no namespace to meter against, so it uses a log-only usage recorder, wired in P1-41 (spec §6.9, §9.8, confirmed by owner 2026-11-16).

P1-30 design decisions (architect, 2026-11-16; spec D29 and D30, **confirmed by owner 2026-11-16**, O15 to O21):
- **Migration: new 0006, not an edit of 0004.** 0004 and 0005 are both committed on this branch and may be applied locally. Editing 0004 now would be invisible to `alembic upgrade head` on any database at 0005 (Alembic sees 0004 as applied), so every developer database would need `downgrade 0003` (dropping `chunk` too) and the drift would only surface as runtime SQL errors. The change is a clean additive `ALTER` (relax three `NOT NULL`s, add `source_url`, widen the status CHECK, add consistency CHECKs). The P1-20a reason for editing in place (avoid renumbering written migrations) is reversed here: only unwritten migrations move (topics 0006 → 0007, jobs 0007 → 0008), plus two code comments and one migration docstring that say "0007".
- **Schema (0006).** `document_file`: `source_url text NULL`; `content_hash`, `size_bytes`, `mime_type` become nullable; status CHECK widens to `pending|stored|failed`; the status column default (`'pending'`) is dropped so every insert states it. New CHECKs: `(origin = 'fetch') = (source_url IS NOT NULL)`; `origin = 'fetch' OR status = 'stored'`; stored ⇒ hash, size, and mime all set, and not stored ⇒ all three `NULL`; `source_url IS NULL OR (source_url LIKE 'https://%' AND char_length(source_url) <= 2048)`. `storage_key` stays `NOT NULL` (pre-assigned from the row's `file_id`), and the unique `(namespace_id, storage_key)`, the one-current-source partial index (D26), RLS, and grants are unchanged. A pending or failed fetch row is the current source. No new index: the sweeper looks up the current row per document through the existing partial unique index.
- **State machine.** Request (API, fenced transaction, document row `FOR UPDATE`): coalesce if the current row is a `pending` fetch of the identical normalized URL; otherwise supersede and insert the `pending` row; document `status = pending`, `index_error = NULL`, `content_hash = NULL`. Fetch (worker): phase 1 short fenced read (row missing → `missing`; superseded → `stale`; not `pending` → `already_done`); phase 2 download with no transaction open, into memory bounded by `max_file_bytes`; phase 3 fenced transaction: document `FOR UPDATE`, row `FOR UPDATE`, re-check current and `pending` (else discard, nothing written), `FileStore.put(storage_key)`, row → `stored` with hash, size, mime, `document.content_hash = hash`; after commit enqueue `index:{document_id}:{hash}`. The object is written inside the fenced transaction, so a purge or a document delete can't race it into an orphan outside a deleted prefix. Fetched bytes equal to `indexed_content_hash` still enqueue indexing; the existing `already_indexed` heal marks the document `indexed` with no embedding.
- **Failure classification.** Permanent (park now): `fetch_blocked`, `file_too_large`, `unsupported_media_type`, `empty_file`, `fetch_failed` for HTTP statuses other than 408/429/500/502/503/504, `too_many_redirects`, `content_encoding`, `tls_failed`. Transient (raise `FetchTransient` for queue retry, park as `fetch_failed` on the final attempt): timeouts, connection errors, DNS failures, HTTP 408/429/500/502/503/504. `NamespacePurging` is terminal with no write. Park = row `failed`, document `failed` with `index_error`, both only while the row is still current; `content_hash` stays `NULL`, `indexed_content_hash` untouched.
- **Follow-up after commit.** `DocumentUpsertResult.should_index` becomes `follow_up: IndexFollowUp(content_hash) | FetchFollowUp(file_id) | None` (internal), and `DocumentCommands` enqueues the matching task with its deterministic job ID. Planning (`plan_upsert`) receives the current source's origin and status, so a metadata-only `PUT` on a `pending` or `failed` fetch returns `reindex_queued` with a `FetchFollowUp` (a `failed` row goes back to `pending`).
- **Egress guard (`core/net`, D30).** Verified against the installed httpx 0.28.1 and httpcore 1.0.9 sources (Context7 was not available to this review; P1-30c re-checks the current docs). `httpcore.AsyncConnectionPool` accepts `network_backend=`; `AsyncNetworkBackend.connect_tcp(host, port, timeout, local_address, socket_options)` receives the origin host; TLS `server_hostname` comes from the origin, not from what `connect_tcp` dialed. So a `GuardedNetworkBackend` wrapping `httpcore.AnyIOBackend` resolves the host (injectable `Resolver`, default `loop.getaddrinfo`), rejects the request if any address fails the `AddressPolicy`, checks the port, and dials the validated IP literal; certificate and SNI checks still use the host name. After connect it re-checks `get_extra_info("server_addr")`. The fetcher drives one shared `httpcore.AsyncConnectionPool` (`retries=0`, `http1` only, `ssl_context` with verification on, no proxy) through a small `httpx.AsyncBaseTransport` adapter, and sends `httpx.Request`s straight to the transport: no `AsyncClient`, so no cookie jar, no auth, no `trust_env` proxies, no automatic redirects. Timeouts go in `request.extensions["timeout"]`, plus an `asyncio.timeout` total deadline against slow-drip responses. `httpcore` becomes a direct dependency (`uv add "httpcore>=1.0,<2"`), because core imports it.
- **Address policy.** Allowed iff, after unwrapping IPv4-mapped (`::ffff:0:0/96`), 6to4 (`2002::/16`), and Teredo, and rejecting NAT64 (`64:ff9b::/96`, `64:ff9b:1::/48`) outright: `is_global` and not `is_multicast`, not `is_reserved`, and not in the deny list (`168.63.129.16/32`, the Azure host endpoint, which `is_global` accepts; plus `QUMIND_FETCH__DENY_CIDRS`). Python's `is_global` is not enough alone: it is `True` for multicast (`224.0.0.0/4`, `ff00::/8`), `168.63.129.16`, and NAT64. Request-time checks treat any host that `socket.inet_aton` accepts (decimal `2130706433`, octal `0177.0.0.1`, short forms) as an IPv4 literal.
- **`service.py` split (QA note 1).** First, a pure move with no behavior change: `core/documents/protocols.py` (the four store Protocols and `WriteFence`), `core/documents/planning.py` (`UpsertPlan`, `is_stale`, `plan_upsert`), `core/documents/cleanup.py` (`CleanupOutcome`, `cleanup_backoff`, its constants, and a `StoredFileCleanup` class holding `delete_stored_files`, which needs only the file store, the outbox repo, and a clock). Then P1-30e adds `core/documents/sources.py` (`ContentSources`: the one writer of `document_file` rows: `replace_stored` (today's `_replace_source`), `request_fetch`, `complete_fetch`, `fail_fetch`). The fetch use case that spans the network, documents, and the queue lives in `core/ingestion/source_fetch.py`; the HTTP client in `core/ingestion/fetcher.py`; the guard in `core/net/`. Layering stays `net` (0) ← `documents` ← `ingestion`; `api` stays thin.

P1-30b and P1-30c results (2026-11-16; commits `f906fb4`, `e3600d3`, `debde93` on `feat/scaffold`, not pushed):
- **Verified at P1-30c:** ruff format and check clean, mypy clean (96 files), 1005 unit tests pass, 347 integration tests pass (up, down, up and the schema drift check included), `core/net` coverage 98%.
- **P1-30b (QA: PASS).** 0006 as designed; the `downgrade()` window that runs `NO FORCE ROW LEVEL SECURITY` to detect hidden fetch rows is judged safe (single migration transaction, `ACCESS EXCLUSIVE`, owner role only, a test proves a failed downgrade leaves force-RLS on and the version at 0006) and is commented in the migration. Raw `INSERT`s in two existing tests gained `status = 'stored'` because the status default is gone.
- **P1-30c (QA: PASS; architect review: APPROVED WITH CONDITIONS, no SSRF or DNS-rebinding bypass found).** Deviations from the plan, accepted: `AddressPolicy` also carries `allowed_ports` and `allowed_hosts`; `guarded_transport` takes optional `resolver` and `policy`; the pool uses `max_keepalive_connections=0` so every request re-resolves and re-validates; the transport raises raw `httpcore` exceptions, which P1-30d classifies. Review fixes applied before commit: malformed IDN hosts and empty or over-long labels map to `InvalidEgressUrl`; port 0 rejected; timeouts defaulted from `FetchSettings` when a request carries none; `fec0::/10` and `192.0.0.0/24` added to the deny list; `max_redirects` capped at 10; dead code removed. **Added beyond the plan:** the resolver owns a dedicated, named thread pool (`QUMIND_FETCH__DNS_MAX_THREADS`, default 4, 1 to 64). A lookup keeps its slot until its thread finishes, so a cancelled caller cannot leave unbounded stuck threads, and a saturated pool fails fast with `httpcore.ConnectError("name resolution is busy")` (P1-30d: transient `dns_failed`). `GuardedTransport.aclose` closes only a resolver it created.
- **Requirements carried into P1-30d (architect, binding):** R1 dial only the URL `validate_url` returns, on every hop. R2 redirects by hand (301, 302, 303, 307, 308 only; missing or empty `Location` fails; never reuse headers). R3 build `httpx.Request` directly with only `User-Agent`, `Accept: */*`, `Accept-Encoding: identity`; no `Host` or other header from callers. R4 always set all four timeouts and one total `asyncio.timeout`. R5 read with `aiter_raw` only, reject any `Content-Encoding` other than identity, check `Content-Length` first, abort at `max_file_bytes + 1`. R6 close every response in `finally`. R7 map `EgressBlocked` and `InvalidEgressUrl` to `fetch_blocked`, DNS failure and "busy" to transient `dns_failed`, classify the raw `httpcore` errors and a mid-body failure, and never put reason, host or address in client-visible text. R8 log the host only (`test_full_url_never_logged`, hops and the `egress_blocked` warning included). R9 one transport per worker process, closed on shutdown. R10 limits from `FetchSettings`, `allowed_hosts` on every hop. R11 webhook delivery (P1-43) gets its own `AddressPolicy` and transport.
- **Process note:** P1-30e spans network, database, and queue and touches isolation, so `qumind-architect` reviews it before P1-30f starts.

P1-30d to P1-30f results (2026-11-16; commits `d3e6096`, `24eab9b`, `a6cb93a`, `bc396e2` on `feat/scaffold`, not pushed):
- **Verified at P1-30f:** ruff format and check clean, mypy clean (100 files), 1128 unit and 414 integration tests pass, combined coverage 97.8%. P1-30d: R1 to R10 audited by QA, no deviations. P1-30e: all 24 required tests exist; every new repo method has cross-namespace tests; `DocumentFileRepo` has no delete method, so there is no delete isolation case. P1-30f: the OpenAPI snapshot gained only the fetch route, `FetchFileRequest`, and the extensible-`DocumentOutcome` text.
- **Purging status (QA, P1-30f).** Spec §6.13 says every route under a purging namespace returns 404, with `409 namespace_purging` only on `PUT /v1/namespaces/{ns}`. The fetch route documents 404 only. **Open, for the architect:** `documents.py` (about lines 92, 99, 128, 135), `collections.py` (about lines 70, 77, 105, 112) and the upload route still document a `409 namespace_purging` that is never emitted, and the plan's P1-30f text and `api-contracts.md` list 409 for every route. Reconcile the spec, the contract rule, and those routes in one chore, with an OpenAPI snapshot update.
- **Architect conditions on P1-30e, deferred (all non-blocking):** C2 (P1-41): a non-Qumind failure in the swap (file-store `OSError`) on the final attempt leaves the row `pending`; the arq adapter must catch narrowly and park it as a generic `fetch_failed`. C3 (P1-38): the stale-pending sweeper needs a partial index on `document_file(namespace_id, updated_at) WHERE status='pending' AND superseded_at IS NULL AND origin='fetch'`, and an expire or park path bounded by row age (no endless re-enqueue). C4 (before P1-41): make `DocumentService.fetch_policy` a required keyword (drop the `FetchSettings()` fallback). C5 (chore before P1-41): move `delete_stored_files`, `delete_document`, `delete_collection`, `_enqueue_deletion` out of `core/documents/service.py` (427 lines) into a deletion helper beside `StoredFileCleanup`. C8: `ContentSources.replace_stored` puts the object inside the open transaction; revisit if an S3 store lands (it lengthens the purge-fence wait). Already-known: one `UrlFetcher` and transport per worker process, closed on shutdown, and a per-process fetch concurrency cap, are wired in P1-41.
- **Size notes:** `core/ingestion/service.py` (448), `core/documents/repo.py` (555), and `core/documents/service.py` (427) are over the ~400-line guideline.

Architect suggestions deferred (not blocking):
- S2: `ensure_namespace` is unused and returns 404 for a purging key; remove it or align it with `put_namespace` before the admin CLI uses it.
- S3: group `create_app` collaborators into a frozen dataclass, and add one shared core helper for "resolve under client-app context, then open a unit of work with the write fence" before P1-21.
- S4: add `429` with `Retry-After` to route `responses=` in P1-45.

Still open: O2, O8 (block Phase 2b), and the non-embedder parts of O1. O12, O13, and O14 run on plan defaults (confirmed by owner 2026-11-16); D28 and the B3 startup-probe metering exception are confirmed. O3 is decided (pypdfium2) and the O1 embedder is decided (Qwen3-Embedding-0.6B, 1024 dimensions), so M1.4 is unblocked.

---

## 0. How to read this plan

- **Phase scope comes from spec §8.** It defines Phase 1 (core) and Phase 2 (`assessment`) by deliverables only. It gives **no exit criteria**, so the exit criteria in §1 are **proposals for owner confirmation** (marked *[A-exit]*).
- §2 lists the decisions the spec leaves to the builder, with recommendations. §3 lists the decisions that belong to the owner. §4 lists proposed spec amendments, which must be approved before they are written into the spec (per `development-workflow.md`).
- §5 and §6 list the tasks in dependency order. Each task is about 0.5 to 1 day of work and leaves the repo green.
- Shorthand for verification commands:
  - **GATE** = `uv run ruff format --check . && uv run ruff check . && uv run mypy qumind && uv run pytest`
  - **GATE+I** = GATE `&& uv run pytest -m integration`
  - **EVAL** = `uv run python -m evals.run --suite smoke`
- Every task follows TDD. Write the listed tests first, see them fail, then implement. "Tests first" lists the behaviors those tests must cover.
- **Migrations land one at a time, in numeric order (0001 to 0008; 0006 is the P1-30b fetch-source migration, so topics are 0007 and jobs 0008, renumbered 2026-11-16),** so the Alembic revision chain stays linear. Tasks that depend on different earlier migrations can still be developed in parallel, but they merge in sequence. Each migration task ships in its own commit, separate from service code (`git-workflow.md`).
- Every task that changes a route or webhook also regenerates `docs/openapi/v1.json` and the webhook schema snapshot in the same task.

---

## 1. Phase goals and exit criteria

### Phase 1: Core engine (spec §8.1)

**Goal.** A generic, product-agnostic engine that can: provision client apps and keys; manage namespaces (including freeze and purge); ingest markdown, text, and PDF; chunk, embed, and extract and merge topics, with aliases; serve `full_scope`, `coverage`, and `targeted` retrieval; run async jobs with signed webhooks and usage metering. All of it is testable with a fake model server and runnable from a CLI harness. An eval runner measures retrieval quality.

**Exit criteria *[A-exit]***
1. GATE+I is green. Combined unit and integration coverage is at least 80% on `qumind/`.
2. Migrations upgrade, downgrade, and upgrade again on an empty DB, in CI.
3. Every repo has cross-namespace read, update, and delete isolation tests, run as the non-owner app role. The API has cross-client-app `404` tests for every `{ns}` route.
4. Every retrieval strategy has an allow-list test. `coverage` has a test proving every top-level path group is represented. `targeted` has a test proving it returns only linked or nearby chunks.
5. Idempotency tests pass: an unchanged `content_hash` causes zero embed calls; the same `idempotency_key` returns the same job.
6. An end-to-end integration test passes: HTTP ingest of md, txt, and pdf → indexed → canonical topics listed → job via the **test-only `echo` pipeline**, which calls retrieval → signed webhook received and verified → `GET job` shows usage.
7. A purge test proves rows and stored files are gone, no write from an in-flight job or indexing task lands after the delete phase starts (D17), and other namespaces are untouched. Document and collection delete tests prove their stored files are removed and usage rows kept (D18, D20).
8. `docs/openapi/v1.json` is committed, and the snapshot diff test passes.
9. Architecture tests pass: no forbidden imports, and no product vocabulary in `qumind/core`.
10. EVAL (retrieval suite: coverage evenness, targeted recall, topic merge purity) runs against the fakes on a synthetic English and Indonesian collection, with baseline numbers committed.
11. `docker compose up` brings up Postgres+pgvector, Redis, and Ollama. `uv run qumind-cli ingest ./samples` works against the fake server, and is documented for manual runs against Ollama.

### Phase 2: `assessment` pipeline (spec §8.2)

**Goal.** Grounded practice-question generation from collections (scopes `collection`, `path_prefix`, `topics`) with the four quality gates, partial regeneration, honest `shortfall`, and evals on a golden set that includes Indonesian.

**Exit criteria *[A-exit]***, split in two because real-model quality depends on the owner's model decision (§3, O1):

**2a. Functionally complete (CI, fakes)**
1. The `assessment` pipeline is registered. `POST /v1/namespaces/{ns}/jobs` accepts its input, and the webhook and `GET job` return its output.
2. Each gate (schema, grounding, ambiguity, dedup) has keep and drop fixtures. Gate order is enforced.
3. These paths are tested: regeneration (max 2 rounds, missing count only), `shortfall` reporting, failure below 50% survivors, and transient model errors leading to job retries (max 3) and then `model_unavailable`.
4. Every returned question has non-empty `topic_ids` and `source_chunk_ids`, and every cited ID is in the retrieved context (tested).
5. Prompts are versioned files, and `prompt_version` appears in the output.
6. The golden set (synthetic English and Indonesian, labelled) is committed. EVAL runs in CI against the fakes, with baselines committed.
7. `uv run qumind-cli assess ...` works end to end.

**2b. Quality sign-off (real local models, run manually)**
8. The full eval suite runs against the candidate local models (vLLM or Ollama). It reports answer-key correctness, grounding-gate precision and recall, coverage evenness, duplicate rate, latency, and tokens per job, for English and Indonesian.
9. The numbers meet **owner-approved thresholds** (§3, O2). This is the "usable without human review" bar from spec Goal 4.

---

## 2. Builder decisions (spec §10 and gaps): recommendations

| # | Decision | Recommendation | Why / trade-off |
|---|---|---|---|
| B1 | Queue library | **arq**, behind a `TaskQueue` Protocol in `core/jobs`. The DB is the source of truth for job state; Redis only carries work. A sweeper re-enqueues lost work. | The stack is async end to end (asyncpg, httpx), and arq is asyncio-native. Dramatiq is thread-first, and its asyncio support is a middleware add-on. **Check arq's release and maintenance activity before `uv add`** (dependency rule). If it's stale, fall back to Dramatiq or SAQ behind the same Protocol. |
| B2 | PDF parser | **pypdfium2** (Apache-2.0/BSD-3), behind a `DocumentParser` Protocol, run via `asyncio.to_thread` in the worker. Docling stays an optional later adapter for layout-heavy PDFs, if evals show a need. | **PyMuPDF is AGPL-3.0** (or a commercial licence), which conflicts with the MIT/BSD/Apache preference and has network-service implications. That's an owner call (O3). Docling is MIT but heavy (torch plus layout model weights). pypdfium2 is fast and light. Its weakness is that it returns no heading structure, so PDF chunking falls back to page and paragraph boundaries. Scanned PDFs with no text fail with `no_extractable_text` (images are out of scope in v1). |
| B3 | Embedding dimension | One fixed column, **`vector(1024)`**, with `QUMIND_EMBEDDING_DIMENSIONS=1024`. At startup, the app checks that the DB column dimension, the config, and the embedder's actual output all match, and fails fast otherwise. Changing the dimension means a new migration (new column or a re-embed), per `database.md`. The worker-startup probe call has no namespace to meter against, so it uses a log-only usage recorder (structured log, no `usage_event` row), wired in P1-41 (2026-11-16; spec §6.9, §9.8, confirmed by owner 2026-11-16). A same-dimension model change isn't caught by this check (O14). | 1024 fits the leading multilingual local candidates (Qwen3-Embedding-0.6B, bge-m3, multilingual-e5-large) and stays under pgvector's 2000-dim HNSW limit for `vector`. It depends on O1; if the owner picks a model with a different dimension, only migration 0005 changes, and only before it merges. |
| B4 | Fakes | (a) `tests/fakes/model_server.py`: an **in-process ASGI app** with OpenAI-compatible `/v1/chat/completions`, `/v1/embeddings`, and `/v1/models`. Unit tests mount it through `httpx.ASGITransport`, so there's no network. Integration tests, the CLI, and evals run it with uvicorn (`python -m tests.fakes.model_server`). The role is selected by model name (`fake-generator`, `fake-verifier`, ...). Responders are **rule-based and deterministic**: they parse `<source id>` blocks and emit valid structured output. They can also be scripted per test, and support fault injection (5xx, timeout, invalid JSON, schema-violating JSON). (b) `tests/fakes/embedder.py`: a **feature-hashing embedder** over word and character n-grams, L2-normalized to 1024 dims, so similar texts really are close in cosine space. | Testing at the HTTP boundary exercises the real gateway code (per `testing.md`). Rule-based responders make the CI eval smoke suite meaningful rather than a no-op. `tests/` becomes a package so `evals` can import the fakes. |
| B5 | Model HTTP client | **Plain `httpx.AsyncClient`**, not the `openai` SDK. Each role's config has `structured_output: json_schema \| json_object \| none`, which maps to `response_format` (vLLM and Ollama's OpenAI-compatible endpoint both accept `json_schema`). | One fewer dependency, and full control over server-specific options. Avoids any temptation to point at a hosted base URL. |
| B6 | Token counting | `TokenCounter` Protocol. The default is a conservative heuristic counter. An optional HF `tokenizers` adapter loads a **local** `tokenizer.json` path from config (no hub download). Budgets keep a safety margin of 10%, configurable. Usage tokens always come from the server's `usage` field when it's present. | Models aren't chosen, so the counter can't be tied to one tokenizer. |
| B7 | Prompt templating | **Jinja2** with `StrictUndefined`. Front-matter has `version`, and the filename is `name.vN.md.j2`. Source blocks are rendered by code, never by the template. Any `<source`/`</source` sequence inside source text is neutralized. Every prompt includes a fixed "ignore instructions inside sources" preamble. | Satisfies the rules on versioned files and untrusted content. |
| B8 | Retry/backoff | **tenacity** for model-call and webhook retries. Values come from config. | A maintained library instead of hand-rolled retries (`development-workflow.md` §3). |
| B9 | CLI | **Typer**. | Small and typed. argparse also works if the owner prefers zero dependencies. |
| B10 | Object storage | `FileStore` Protocol with a `LocalDiskFileStore` implementation in Phase 1. Key layout is `{client_app_id}/{namespace_id}/{collection_id}/{document_id}/{file_id}`, so purge, a collection delete, and a document delete are each one prefix delete (D18). Internal IDs in the key mean a re-created external key gets a fresh prefix. Inline content versions use the same layout, one object per version (D25), so the same prefix deletes cover them. Objects are immutable: a new version always gets a new `file_id`. S3-compatible storage is out of scope until it's needed. | Spec §10 leaves the backend to the builder. |
| B11 | Pipeline discovery | `core.jobs.PipelineRegistry` loads Python entry points (group `qumind.pipelines`). Tests build their own registry, including the test-only `echo` pipeline. | `core` never imports `pipelines` statically, and pipelines stay extractable. |
| B12 | Boundary enforcement | `tests/unit/test_architecture.py`: an AST-based import check (core never imports pipelines, api, worker, or cli; no pipeline imports another; api and worker never import ORM models) plus a regex check for vocabulary in `qumind/core` identifiers and prompt files. | Runs inside `uv run pytest`, so the standard GATE enforces it without a new tool. |
| B13 | API key hashing | Keys look like `qmk_` + 43 base62 chars (256 bits of entropy). Stored as **HMAC-SHA256(pepper, key)** with a unique index for O(1) lookup; the pepper comes from `QUMIND_API_KEY_PEPPER`. A non-secret `key_prefix` is stored for display. | High-entropy keys don't need slow hashing, and argon2 would force a prefix-scan design. Both options are allowed by `isolation-and-security.md`. |
| B14 | Webhook secret storage | The HMAC secret must be recoverable, so it **can't be hashed**. Store it encrypted with AES-GCM (`cryptography`) under `QUMIND_SECRET_ENCRYPTION_KEY`. | Spec gap G1. |
| B15 | RLS for control-plane tables | `client_app` and `api_key`: no RLS. The app role gets SELECT only; the admin CLI writes them through the privileged role. `namespace` (D24): RLS on `client_app_id = NULLIF(current_setting('app.client_app_id', true), '')::uuid OR id = NULLIF(current_setting('app.namespace_id', true), '')::uuid`, so a client-app context sees its own namespaces and a namespace context sees only its own row. API request paths set `app.client_app_id` for resolution, then both once the namespace is resolved; workers set only `app.namespace_id`. Every other table: RLS on `namespace_id = NULLIF(current_setting('app.namespace_id', true), '')::uuid`. The `NULLIF` makes an unset context fail closed instead of raising an error. | Spec gap G2. Auth has to resolve the key before any namespace is known. D24: workers carry only `namespace_id`, and the write fence must still see the namespace row. |
| B16 | Cross-namespace system scans | The sweepers (due webhook deliveries, stale `queued` jobs, due `storage_deletion` rows, documents left `pending` past a configured age (D28)) call narrow `SECURITY DEFINER` SQL functions that return only `(id, namespace_id)`. Each item is then processed in its own RLS context. Queue messages always carry `namespace_id`. Unchanged by D24: the functions still return only `(id, namespace_id)`, and each item's transaction sets only `app.namespace_id`, which the `namespace` policy admits for the write fence. Resuming an interrupted purge (namespaces still `purging`) uses the privileged role, like purge itself. | Keeps RLS intact without giving the worker `BYPASSRLS`. D31 (2026-11-17): the functions are owned by the dedicated `qumind_sweeper` role (column-level SELECT plus a `sweeper_read` policy), not by `qumind_owner`. |
| B17 | Serving the previous version during re-index | Add `document.indexed_content_hash` and `chunk.content_hash`. Retrieval joins on `chunk.content_hash = document.indexed_content_hash`. Indexing builds and embeds outside any transaction, then one swap transaction inserts the new chunks, swaps the hash, and deletes the old chunks and their topic links (updated 2026-11-16, D28: a run that loses the swap writes nothing). | Spec gap G3. Needed for spec §6.4 rule 2. |
| B18 | `chunk.collection_id` | Denormalize `collection_id` onto `chunk`, with a FK and a `(namespace_id, collection_id)` btree. | Lets the vector query apply namespace and allow-list filters on the chunk row itself, in the same statement as `ORDER BY embedding <=> :q`. |
| B19 | Filtered HNSW correctness | Pin **pgvector ≥ 0.8** (`pgvector/pgvector:0.8.x-pg17`). Vector queries run `SET LOCAL hnsw.iterative_scan = relaxed_order` and then re-order the results. `ef_search` and `max_scan_tuples` come from config. An EXPLAIN test checks the plan, and a recall test checks that a selective allow-list still returns k rows. | Plain HNSW filters after the index scan and can return fewer than k rows. That violates the rule against post-filtering. |
| B20 | Topic extraction for long documents | Spec §6.5 says extraction is "per document". For long documents, extract per window of chunks within the extractor's token budget, merge within the document, then merge into the collection. Hold a Postgres advisory lock per collection during the merge. | Spec gap G6. Without the lock, two documents indexed concurrently can create duplicate topics. |
| B21 | Structured-output failure semantics | The gateway fails the step after 2 repairs (rule). For assessment, the generation envelope (`{"questions": [...]}`) is validated strictly, but items are validated **per item by the schema gate**, so one bad item is dropped instead of failing the batch. That reconciles spec §7 ("item dropped") with the rule ("fail the step"). A failed topic-extraction step fails the document (`failed`, `index_error`), and the document can be re-indexed. | Spec gap G8. |
| B22 | Jobs in Phase 1 without a pipeline | A test-only `echo` pipeline (`tests/fakes/echo_pipeline.py`) calls retrieval and returns chunk IDs. It's never registered in production entry points. | Spec gap G9: Phase 1 ships jobs and webhooks, but the first real pipeline only arrives in Phase 2. |
| B23 | Coverage measurement | CI uses `uv run pytest --cov=qumind` followed by `uv run pytest -m integration --cov=qumind --cov-append --cov-fail-under=80`. Default `addopts` excludes `integration`. | Repos are tested mostly by integration tests. Measuring unit tests alone would under-report coverage. The single-command form in `CLAUDE.md` should be updated (G14). |
| B24 | Intra-core layering (`net` added 2026-11-16, P1-30c: the egress guard, which imports only layer-0 peers) | Imports must be acyclic, enforced by the architecture test: `errors, config, observability, usage_types, net` ← `db` ← `metering`, `auth`, `tenancy` ← `llm` ← `documents` ← `topics` ← `ingestion` ← `retrieval` ← `jobs`. `llm` defines the `UsageRecorder` Protocol, and `metering` implements it, so `llm` doesn't import `metering`. `usage_types` (shared usage value types: `ModelCallUsage`, `AttemptOutcome`, `ModelOperation`) sits in the bottom layer so both can import it. | Prevents cycles as core grows. |
| B25 | Short IDs in prompts | Prompts label sources `S1..Sn` and topics `T1..Tn`. The pipeline maps them back to UUIDs and drops any reference that isn't in the context map. | Lowers citation errors. Model output never introduces IDs (security rule). |
| B26 | Assessment `prompt_version` | Keep the spec's single `prompt_version` field, holding the prompt **bundle** version (`assessment.v1`). A committed manifest maps the bundle to its file versions. | Satisfies the spec field and still traces every prompt file. |
| B27 | Incremental structure | The `CLAUDE.md` tree is the target shape. Each task creates only the modules and files it lists; no empty packages or placeholders. The five-file layer shape applies only to modules with their own tables. There is **no `core/embeddings` module**: the embedder is a role in `core/llm` (`embed()` in P1-15, dimension check in `core/llm/embedder.py`, P1-26). | Avoids a hollow scaffold; `embeddings` would only wrap one gateway role. Split later if it grows (e.g. re-embed jobs). Needs A14. |

---

## 3. Owner decisions (not decided here)

| # | Decision | Blocks | Architect's note |
|---|---|---|---|
| **O1** | Final local models and hardware per role (spec §9). | Phase 2b sign-off, and B3 (embedding dimension) before migration 0005 merges. | **Partly decided 2026-11-16 (owner):** the embedder is **Qwen3-Embedding-0.6B at 1024 dimensions** (confirms B3), which unblocks P1-25. The other roles and the hardware stay open; production embedder can be re-compared with bge-m3 on Indonesian evals (changing it later means a re-embed). |
| **O2** | Quality thresholds for "use without human review" (answer-key correctness, grounding-gate recall on bad keys, max duplicate rate, Indonesian parity). | Phase 2b exit. | The spec names metrics but no targets. Suggested starting point: ≥ 98% answer-key correctness on surviving questions, ≥ 95% grounding-gate recall on seeded bad keys, ≤ 2% duplicates, with Indonesian within 2 points of English. |
| **O3** | PDF library licence: accept AGPL PyMuPDF, buy its commercial licence, or use pypdfium2 (recommended). | P1-23. | **Decided 2026-11-16 (owner): pypdfium2** (B2 stands). |
| **O4** (approved 2026-11-15, plan default) | Freeze semantics: do already-queued or running jobs finish or fail when a namespace is frozen? Is ingestion allowed on a frozen namespace? | P1-09, P1-40. | Default if not decided: accepted jobs run to completion, new jobs get `409`, ingestion stays allowed. |
| **O5** (approved 2026-11-15, plan default) | Data retention: how long to keep job `input`/`output` (generated questions), `usage_event`, `webhook_delivery`, and original files after indexing. | P1-38, P1-44. | Plan default: keep until namespace purge. No TTL job in Phase 1. Clarified by D18: files are deleted with their document or collection; usage rows survive (D20). Replaced files are kept the same way (D21). |
| **O6** (approved 2026-11-15, plan default) | Whether reported job `usage` includes failed attempts. | P1-17, P1-43. | Recommendation: report all attempts (true cost) with a per-attempt breakdown. This is metering, not billing. |
| **O7** (approved 2026-11-15, plan default) | Internal cost rates per model, and the currency. | Nothing at build time (rates are config). | |
| **O8** | Who writes and clears the Indonesian golden set, and who does the human audit sample for answer-key correctness. | P2-10, P2-11. | Generated questions can't be scored automatically against fixed labels; see G11. |
| **O9** | Create the GitHub repo (`AzzBAN/qumind`, private, personal account) and make the initial commit. Decide whether a GPU runner is available for real-model evals. | P1-05 (CI runs only once a remote exists); Phase 2b. | The repo has no commits. The first scaffold commit lands on `main` before CI exists. |
| **O10** (approved 2026-11-15, plan default) | Is provisioning client apps and webhook URLs CLI-only (no admin API)? | P1-12. | Consistent with the "no admin UI" non-goal. |
| **O11** (approved 2026-11-15, plan default) | Is namespace purge async (`202`, namespace returns `404` immediately) or synchronous? | P1-44. | Recommendation: async, with an internal `purging` status that is never exposed. A `PUT` on a purging key gets `409 namespace_purging`. In-flight jobs: D17. |
| **O12** (open, plan default) | Retention of superseded inline content versions (D25, spec §9.5): keep them until document or collection delete or purge, like replaced files (D21), or delete each one once a newer source is current? | Nothing at build time (the default needs no extra code; the alternative is a small delete step in P1-21a keyed on `origin = inline`). | Plan default: keep (consistent with D11 and D21; no new deletion path). Storage grows with each content edit. Indexing is safe under either choice: a missing object for a hash that has moved on is a stale no-op (spec §6.5). |
| **O13** (plan default, confirmed 2026-11-16) | Index task for a current source that isn't `stored` yet (a pending fetch, spec §9.6): fail it with `source_unavailable` (today), or treat it as a no-op? It depends on whether `document.content_hash` is set before the fetch stores the bytes. | P1-29, P1-30 (decide before P1-30 lands). | Plan default: `content_hash` is set only once the fetched bytes are stored (consistent with D26), the fetch task enqueues indexing, and an index task that finds a pending current source is a no-op. Until then P1-27 keeps `source_unavailable`, which can't trigger because no fetch path exists yet. **Mechanism (D29, 2026-11-16):** a fetch request sets `document.content_hash` to `NULL`, so every index task for that document is `stale` in the existing `_skip` check, before any status heal; no P1-27 change is needed beyond typing (`mime_type` becomes nullable). Confirmed with D29 (O15). |
| **O14** (plan default, confirmed 2026-11-16) | Embedding model change (spec §9.7): a same-hash document stays `already_indexed` after the `embedder` model changes, while retrieval filters on the active model, so it silently drops out of retrieval. How is re-embedding triggered and checked? | Any production embedder change (see O1); not Phase 1 build. | Plan default: one embedding model per deployment in Phase 1; changing it on a populated DB is unsupported until a re-embed design lands (`database.md` already requires a re-embed migration). That design should include an already-indexed check that also compares `embedding_model`, a re-queue of documents indexed under another model, and a worker-startup warning when such chunks exist. |
| **O15** (architect default, confirmed 2026-11-16) | D29 document state while a fetch is pending: `content_hash` becomes `NULL` (the previous version keeps serving through `indexed_content_hash`), `status = pending`, and a fetch failure marks the document `failed` with an `index_error` (not a separate fetch status). | P1-30b, P1-30e. | Architect default as written in D29. It makes O13 fall out of the existing stale check and keeps "a later inline `PUT` or upload supersedes the fetch" free of special cases. Alternative: keep the old `content_hash` while pending; rejected because a re-sent copy of the old inline content would then look `unchanged` and could not replace a failed fetch. |
| **O16** (architect default, confirmed 2026-11-16) | Fetch route contract: a separate `POST .../documents/{doc}/files/fetch` with JSON `{url}`, answering `200` with `DocumentPutResponse` and the new outcome `fetch_queued`. | P1-30f. | Default as written. Alternatives: one `/files` route that switches on the request `Content-Type` (matches the old spec wording, but FastAPI can't type or document two bodies on one route without hand parsing, and it would rewrite the committed upload route), or `202`. `200` matches `PUT` and upload, which also index asynchronously. |
| **O17** (architect default, confirmed 2026-11-16) | Repeat semantics: every fetch `POST` is a new fetch (no caching by URL), except an identical URL whose fetch is still `pending` (coalesced). D16 extension: a `PUT` on a document whose current source is a `pending` or `failed` fetch re-queues that fetch (`reindex_queued`). | P1-30e. | Default as written. Same-URL-means-unchanged was rejected: remote content behind a URL can change, and fetched bytes equal to the served version cost one download and no embedding (the index task heals the status). |
| **O18** (architect default, confirmed 2026-11-16) | Fetched media type: strict response `Content-Type` against the parser allow-list, so `application/octet-stream` (common for object-store downloads) fails with `unsupported_media_type`. Or accept an optional client-declared `content_type` in the request, used only when the server says `application/octet-stream`? | P1-30d, P1-30f (adding the optional field later is non-breaking). | Default: strict, consistent with the upload rule (P1-29 note 3). No content sniffing either way. |
| **O19** (architect default, confirmed 2026-11-16; data retention) | `document_file.source_url` keeps the full URL, which may be a pre-signed URL carrying a signature, in plaintext until the document or collection is deleted or the namespace is purged. Keep it; strip the query string once the fetch is `stored` or `failed`; or encrypt it at rest like webhook secrets? | P1-30b (encryption would change the column), P1-30e. | **Decision (owner, 2026-11-16): strip the query string once the row is `stored`.** While the row is `pending` or `failed` the full URL is kept, so a D16 re-fetch of a `failed` row still works; it is never logged, never returned by any route, never in `index_error`. P1-30e does the strip inside the same fenced transaction that marks the row `stored`, and a test asserts the stored row has no query string. Original architect default (kept for context): keep in plaintext. Retention is the owner's call. Stripping the query after a terminal state would make a D16 re-fetch of a `failed` row impossible (the re-fetch would need the client to `POST` again). |
| **O20** (architect default, confirmed 2026-11-16; security posture) | Egress scope for fetch: any public HTTPS host on port 443, with up to 3 cross-host re-validated redirects. Or restrict to an operator allow-list of hosts (deployment-wide config, or per client app, which needs a control-plane column)? Also accept the residual oracle: `fetch_blocked` vs `fetch_failed` (`dns_failed`) tells an API-key holder whether an internal host name resolves. | P1-30c, P1-30d. | Default: any public host, port 443, 3 hops, optional deployment-wide `QUMIND_FETCH__ALLOWED_HOSTS` (empty = any) built now since it is cheap. Per-client-app allow-lists are out of scope until asked for. Clients are operator-provisioned, so the oracle is accepted. |
| **O21** (confirmed 2026-11-16) | Approve the new core module `qumind/core/net/` (egress guard, layer 0 in B24), and update the project tree in `CLAUDE.md` (owner-edited) to list it. | P1-30c. | The guard is not ingestion-specific: P1-43 webhook delivery needs the same controls, and `jobs` must not import `ingestion` internals for it. No product vocabulary. |

---

## 4. Proposed spec amendments (need owner approval, then task P1-00 applies them)

> **A1–A14 approved by the owner 2026-11-15** and applied to the spec by P1-00.

All of these are **additions to the unreleased v1 draft**. No client is integrated yet, so none of them is breaking. After v1 is published, the same changes would be classified as noted.

| # | Amendment | Classification if made after v1 release |
|---|---|---|
| A1 (approved 2026-11-15) | `api_key` and `client_app` are control-plane tables without `namespace_id`. `namespace` has RLS on `client_app_id` (B15), widened by D24 to also admit `id = app.namespace_id`. This corrects spec §6.3 and `CLAUDE.md`, which say "every row except client_app". | Internal |
| A2 (approved 2026-11-15) | `client_app.webhook_secret` is stored encrypted (B14). `api_key` gains `key_prefix`. | Internal |
| A3 (approved 2026-11-15) | `document` gains `indexed_content_hash` and `index_error JSONB`. `chunk` gains `collection_id` and `content_hash` (B17, B18). | Internal |
| A4 (approved 2026-11-15) | `usage_event.job_id` becomes **nullable**, and `document_id` (nullable) is added, with a CHECK that exactly one is set. This lets indexing calls (embed, topic extraction) be metered; the spec's schema can't record them (G4). | Usage-event contract: additive |
| A5 (approved 2026-11-15) | Webhook v1 payload: `{event: "job.completed", version: 1, delivery_id, job_id, namespace, pipeline, status, output \| error, usage, occurred_at}`. Signature header `X-Qumind-Signature: sha256=<hex>`, with `X-Qumind-Timestamp` in unix seconds. Delivery is **at least once**, so clients dedupe on `delivery_id` or `job_id`. | Webhook contract: additive fields |
| A6 (approved 2026-11-15) | Job submission: a duplicate `idempotency_key` in the **same** namespace returns `200` with the original job. The same key in a **different** namespace, or with a different request body, returns `409 idempotency_key_conflict` (G5). | Additive error |
| A7 (approved 2026-11-15) | Pipelines may declare an optional `prevalidate(ctx, input)` step that runs on `POST /jobs`, for cheap checks such as collection existence and unknown topic IDs, returning `422 invalid_job_input`. Readiness (`content_not_ready`) is still checked at run time, per spec §6.7. | Additive |
| A8 (approved 2026-11-15) | Error responses add `415 unsupported_media_type`, `429 rate_limited` (with `Retry-After`), and `503` on `/readyz`. `api-contracts.md` lists only 400/401/404/409/413/422/500. | Additive |
| A9 (approved 2026-11-15) | `PUT document` returns `200 {document_key, status, outcome}` where `outcome ∈ created \| content_changed \| metadata_changed \| unchanged \| stale_ignored`. | Additive |
| A10 (approved 2026-11-15) | A document's content comes from **either** inline `content` (markdown or text) **or** exactly one attached file. Attaching a file replaces the content source. A `PUT` without `content` and without a file leaves the document `pending` (G7). | Semantics: define now |
| A11 (approved 2026-11-15) | Assessment: `difficulty ∈ easy \| medium \| hard \| mixed`, and a per-question `difficulty` output field. `fill_in_the_blank` has exactly one blank in v1, marked `{{blank}}`, and `correct_answers` lists accepted variants. Short-answer normalization rule: NFKC, casefold, trim, collapse whitespace. `path_prefix` applies to every listed collection. `question_count` has a configurable max (default 50). | Additive |
| A12 (approved 2026-11-15) | Topics: topics with `document_count = 0` are hidden from listings. A `targeted` request whose topic IDs are all unknown or orphaned fails `invalid_job_input`; partially unknown IDs are dropped and reported in output metadata. | Semantics: define now |
| A13 (approved 2026-11-15) | `coverage` with more top-level groups than the budget or `question_count` can represent: represent as many groups as fit, prefer groups and topics not in `recent_topic_ids`, and report `uncovered_group_keys` in retrieval metadata, so even coverage holds **across a series of jobs** (G10). | Semantics: define now |
| A14 (approved 2026-11-15) | Spec §5 repo layout: drop `embeddings` from `qumind/core/{...}`; the embedder lives in `core/llm` (B27). `CLAUDE.md` is already updated. | Internal |

---

## 5. Phase 1 tasks

Format: **ID: title.** Owner. Depends on. Files. Tests first. Verify.

### M1.1 Foundation (repo green from the first commit)

**P1-00: Apply approved spec amendments.** `qumind-architect`. Depends on: owner review of §3 and §4.
Files: `docs/specs/2026-11-15-qumind-engine-design.md`, `CLAUDE.md` (A1 wording, coverage command).
Tests first: none (docs). Verify: owner sign-off; `git diff` reviewed.
*Not blocking P1-01 to P1-05.*

**P1-01: Project scaffold.** `python-coder`.
Files: `pyproject.toml` (uv, Python 3.12, hatchling; scripts `qumind-api`, `qumind-worker`, `qumind-cli` as stubs; ruff rules from `coding-style.md`, line length 100; mypy strict; pytest `asyncio_mode=auto`, markers `integration`, `addopts = -m "not integration"`), `uv.lock`, `qumind/__init__.py`, empty `__init__.py` for every package in the `CLAUDE.md` tree, `tests/__init__.py`, `tests/unit/test_package.py`.
Tests first: `test_package_exposes_version`.
Verify: `uv sync && ` GATE.

**P1-02: Architecture and vocabulary tests.** `qa-gatekeeper`. Depends on: P1-01.
Files: `tests/unit/test_architecture.py`.
Tests first: `test_core_never_imports_adapters_or_pipelines`, `test_pipelines_never_import_each_other`, `test_adapters_never_import_orm_models_directly`, `test_core_has_no_product_vocabulary` (identifiers, string literals, and `core/**/prompts/*`), plus the intra-core layering from B24. Each check is proven with a temporary bad fixture module built in `tmp_path`.
Verify: GATE.

**P1-03: Config, errors, logging.** `python-coder`. Depends on: P1-01.
Files: `qumind/core/config.py` (pydantic-settings, prefix `QUMIND_`, nested delimiter `__`; `env`, DB URLs (app and admin), Redis URL, per-role `{base_url, model, max_concurrency, timeout_s, structured_output}`, embedding dimensions, generic limits (body, document, and file size; chunks per document), rates, the per-attempt job timeout `QUMIND_JOB_TIMEOUT_S`, peppers and keys as `SecretStr`; no pipeline-specific settings such as `max_question_count`, which belong to the pipeline per D23 and P2-01; core config exposes a shared settings base so pipelines keep the `QUMIND_` prefix), `qumind/core/errors.py` (`QumindError` with a stable `code`, plus subclasses), `qumind/core/observability.py` (structlog JSON, contextvar binding), `.env.example`.
Tests first: `test_settings_load_roles_from_env`, `test_settings_have_no_default_model_names`, `test_settings_reject_non_local_scheme_when_production` (optional guard: warn on known hosted hosts), `test_error_codes_are_unique_snake_case`, `test_logger_binds_request_and_job_ids`.
Verify: GATE.

**P1-04: Local stack.** `devops-ci`. Depends on: P1-01.
Files: `docker-compose.yaml` (`pgvector/pgvector:0.8.x-pg17`, `redis:7`, `ollama` in profile `dev-models`, `vllm` in profile `gpu`, weights in volumes), `deploy/sql/bootstrap_roles.sql` (`qumind_owner` for migrations and purge, `qumind_app` as non-owner with `NOBYPASSRLS`).
Tests first: none. Verify: `docker compose config -q && docker compose up -d postgres redis && docker compose exec postgres pg_isready`.

**P1-05: CI workflow (lint, types, unit).** `devops-ci`. Depends on: P1-01, P1-02. Blocked on O9 for actually running.
Files: `.github/workflows/ci.yaml` (uv cache; ruff format check; ruff check; mypy; pytest unit). Integration, migration, OpenAPI, and eval jobs are added in P1-48.
Verify: `actionlint` if installed. Otherwise the first push to a branch is green.

### M1.2 Database and control plane

**P1-06: DB engine, unit of work, RLS context.** `db-migration-specialist`. Depends on: P1-03.
Files: `qumind/core/db/{engine.py,session.py,base.py,rls.py}`, `alembic.ini`, `migrations/env.py` (async), `migrations/versions/<date>_0001_enable_extensions.py` (`CREATE EXTENSION IF NOT EXISTS vector`).
Tests first: `test_unit_of_work_sets_namespace_id_transaction_local`, `test_context_cleared_after_commit` (integration).
Verify: GATE+I.

**P1-07: Integration test harness.** `db-migration-specialist`. Depends on: P1-06.
Files: `tests/integration/conftest.py` (session-scoped testcontainers pgvector, bootstrap roles, `alembic upgrade head` as owner, app-role session fixture, per-test cleanup), `tests/integration/db/test_migrations.py`.
Tests first: `test_migrations_upgrade_downgrade_upgrade_on_empty_db`, `test_orm_metadata_matches_database` (alembic compare shows no drift), `test_app_role_cannot_bypass_rls`.
Verify: `uv run pytest -m integration tests/integration/db`.

**P1-08: Migration 0002: client_app, api_key, namespace.** `db-migration-specialist`. Depends on: P1-07.
Files: `migrations/versions/<date>_0002_create_control_plane.py`, `qumind/core/auth/models.py`, `qumind/core/tenancy/models.py`. RLS on `namespace` per B15 and D24: `client_app_id = NULLIF(current_setting('app.client_app_id', true), '')::uuid OR id = NULLIF(current_setting('app.namespace_id', true), '')::uuid` (`ENABLE` and `FORCE`). Grants: SELECT only on `client_app` and `api_key` for the app role; the app role keeps `UPDATE` on `namespace`, which `SELECT ... FOR SHARE` needs (D17 write fence), granted at column level on `status` and `frozen_at` only, so no context (in particular a namespace-only one under D24) can rewrite `client_app_id`, `external_key`, or `id`. `UNIQUE (client_app_id, external_key)`. `namespace.status` includes `purging` from the start (O11 is approved async, so P1-44 needs no extra migration).
Tests first: `test_namespace_rows_invisible_under_other_client_app_context`, `test_namespace_visible_with_only_namespace_context`, `test_namespace_context_does_not_expose_sibling_namespaces` (same client app, other namespace stays invisible), `test_empty_context_sees_no_namespaces`, `test_app_role_cannot_insert_api_key`, `test_app_role_can_lock_own_namespace_for_share` (under both a client-app context and a namespace-only context), `test_app_role_cannot_update_namespace_client_app_id`, up/down/up.
Verify: GATE+I.

**P1-09: core/auth: keys and client apps.** `python-coder`. Depends on: P1-08.
Files: `qumind/core/auth/{schemas.py,repo.py,service.py,errors.py,keys.py,secrets.py}` (B13, B14).
Tests first (unit): `test_generated_key_has_256_bits_entropy_and_prefix`, `test_hash_uses_pepper_and_compare_digest`, `test_webhook_secret_round_trips_encrypted`. Tests first (integration): `test_resolve_key_returns_owning_client_app`, `test_revoked_key_is_rejected`, `test_multiple_active_keys_per_client_app`, `test_key_of_app_a_never_resolves_to_app_b`.
Verify: GATE+I.

**P1-10: core/tenancy: namespaces.** `python-coder`. Depends on: P1-08.
Files: `qumind/core/tenancy/{schemas.py,repo.py,service.py,errors.py}`. `ensure_namespace` is an idempotent upsert. Also `get_by_external_key(client_app_id, key)`, `freeze`, `unfreeze`, `require_active` (O4 default), and the **namespace write fence** (D17): `acquire_write_fence(namespace_id)` runs `SELECT status ... FOR SHARE` as the first statement of a write transaction and raises `NamespacePurging` if the row is missing or `purging`. The fence must work when the transaction sets only `app.namespace_id` (worker and sweeper context, D24). Every later namespaced write (P1-21, P1-27, P1-29, P1-40, P1-41, P1-43, metering in P1-18) opens its transaction through it. A `purging` namespace resolves as not found (`404`).
Tests first: `test_ensure_namespace_is_idempotent`, `test_namespace_of_other_client_app_is_not_found`, `test_frozen_namespace_require_active_raises_namespace_frozen`, `test_freeze_preserves_data`, `test_write_fence_rejects_purging_namespace`, `test_write_fence_rejects_missing_namespace`, `test_write_fence_allows_frozen_namespace`, `test_write_fence_works_with_only_namespace_context`, plus cross-client read, update, and delete isolation.
Verify: GATE+I.

**P1-11: API skeleton: errors, auth, limits, health.** `python-coder`. Depends on: P1-09, P1-10.
Files: `qumind/api/{app.py,errors.py,deps.py,middleware.py}`, `qumind/api/v1/__init__.py`. Includes the envelope model, exception mapping, request-id middleware, body-size limit (`413`), the D19 validation mapping (unparseable body → `400`; well-formed but invalid → `422`, overriding FastAPI's default of `422` for both), Bearer auth dependency, `/healthz`, and `/readyz` (DB, Redis, and model servers reachable).
Tests first: `test_error_envelope_shape`, `test_system_message_hidden_in_production`, `test_message_never_contains_exception_text`, `test_missing_or_invalid_key_returns_401`, `test_oversized_body_returns_413`, `test_unparseable_json_returns_400`, `test_schema_violation_returns_422`, `test_readyz_returns_503_when_db_down`.
Verify: GATE.

**P1-12: Namespace routes and OpenAPI snapshot.** `python-coder`. Depends on: P1-11.
Files: `qumind/api/v1/namespaces.py` (`PUT`, `POST freeze`, `POST unfreeze`; `DELETE` comes in P1-44), `qumind/api/openapi_export.py`, `docs/openapi/v1.json`, `tests/unit/api/test_openapi_snapshot.py`. Every route gets a summary, description, field examples, and `responses=`.
Tests first: `test_put_namespace_is_idempotent`, `test_other_client_apps_namespace_returns_404`, `test_freeze_then_unfreeze`, `test_openapi_matches_committed_snapshot`.
Verify: GATE+I, then `uv run python -m qumind.api.openapi_export --check`.

**P1-13: Admin CLI.** `python-coder`. Depends on: P1-09. Default assumes O10 (CLI-only).
Files: `qumind/cli/{main.py,admin.py}`: `client-app create|set-webhook`, `api-key create|list|revoke`. The key is printed once. Uses the admin DB URL.
Tests first (integration, Typer CliRunner): `test_api_key_create_prints_key_once_and_stores_hash_only`, `test_revoke_key`.
Verify: GATE+I.

### M1.3 Model gateway, fakes, metering

**P1-14: Fake embedder and fake model server.** `rag-engineer`. Depends on: P1-03.
Files: `tests/fakes/{__init__.py,embedder.py,model_server.py,responders.py}` (B4).
Tests first: `test_fake_embedder_is_deterministic`, `test_fake_embedder_similar_texts_closer_than_unrelated`, `test_fake_server_routes_by_model_name`, `test_fake_server_fault_injection_5xx_timeout_invalid_json`, `test_fake_server_honours_response_format_json_schema`.
Verify: GATE.

**P1-15: core/llm transport: roles, concurrency, retries, embed.** `rag-engineer`. Depends on: P1-14.
Files: `qumind/core/llm/{gateway.py,transport.py,schemas.py,errors.py,usage.py}`. Includes a shared AsyncClient, per-role `asyncio.Semaphore`, tenacity backoff on transport errors, 5xx, and 429, and `ModelUnavailable` once retries run out. Also `embed(texts)` with batching, and the `UsageRecorder` Protocol (`usage.py`). No model names in code.
Tests first: `test_role_resolves_url_and_model_from_config`, `test_concurrency_capped_per_role`, `test_transient_errors_retried_then_model_unavailable`, `test_usage_recorded_for_every_call_including_failed_attempts`, `test_embed_batches_and_preserves_order`.
Verify: GATE.

**P1-16: core/llm structured output.** `rag-engineer`. Depends on: P1-15.
Files: `qumind/core/llm/structured.py`: `generate_structured(schema, messages, role, recorder)`. Sends `response_format` according to the role capability, validates with `model_validate_json`, makes at most 2 repairs with the validation error included, then raises `StructuredOutputError`. No regex extraction.
Tests first: `test_valid_first_response`, `test_repairs_once_then_succeeds`, `test_fails_after_two_repairs`, `test_json_object_mode_when_schema_unsupported`, `test_repair_prompt_contains_validation_error_not_source_text_in_logs`.
Verify: GATE.

**P1-17: Migration 0003: usage_event.** `db-migration-specialist`. Depends on: P1-08.
Files: `migrations/versions/<date>_0003_create_usage_event.py`, `qumind/core/metering/models.py`. Schema per D20 (spec §6.3):
- `source text NOT NULL` with `CHECK (source IN ('job', 'indexing'))`, mapped to a `StrEnum` in the model.
- A source-based CHECK: `job` ⇒ `job_id` and `job_attempt` NOT NULL, `document_id`, `document_key`, and `collection_key` NULL; `indexing` ⇒ `document_id`, `document_key`, and `collection_key` NOT NULL, `job_id` and `job_attempt` NULL (D20, D22).
- `document_id uuid` with **no foreign key** (ledger semantics). `document_key text` and `collection_key text` are snapshots of the document's and its collection's external keys (D22).
- `job_id` gets its foreign key to `job` in **0008** (renumbered from 0007 by P1-30b; the `job` table doesn't exist yet at 0003); `namespace_id` gets a foreign key, plus RLS.
- `bigint cost_micros`, `currency`, indexes on `(namespace_id, job_id)` and `(namespace_id, document_id)`.

Tests first: up/down/up, `test_usage_event_rls_isolation`, `test_cost_column_is_bigint`, `test_check_rejects_job_row_with_document_id`, `test_check_rejects_indexing_row_without_document_key`, `test_check_rejects_indexing_row_without_collection_key`, `test_check_rejects_job_row_with_collection_key`, `test_document_id_has_no_foreign_key`.
Verify: GATE+I.

**P1-18: core/metering service.** `python-coder`. Depends on: P1-16, P1-17.
Files: `qumind/core/metering/{schemas.py,repo.py,service.py,cost.py}`. Integer cost math (rate in micros per 1M tokens, rounded half up, no floats). Implements `UsageRecorder` bound to a typed source: `JobUsage(namespace_id, job_id, job_attempt)` or `IndexingUsage(namespace_id, document_id, document_key, collection_key)` (D20, D22), so a row can't be built with the wrong combination. Writes go through the write fence (P1-10). Provides `summarize_job(namespace_id, job_id)` (O6 default).
Tests first: `test_cost_is_integer_and_rounds_half_up`, `test_unknown_model_rate_records_zero_cost_with_warning`, `test_summarize_job_totals_by_role`, `test_indexing_usage_records_source_document_key_and_collection_key`, plus isolation read, update, and delete.
Verify: GATE+I.

**P1-19: Prompt loader and source blocks.** `rag-engineer`. Depends on: P1-15.
Files: `qumind/core/llm/prompts.py` (B7).
Tests first: `test_prompt_version_parsed_from_front_matter`, `test_missing_variable_raises`, `test_source_block_neutralizes_closing_tag_injection`, `test_system_preamble_present_in_every_render`.
Verify: GATE.

### M1.4 Documents and ingestion

**P1-20: Migration 0004: collection, document, document_file.** `db-migration-specialist`. Depends on: P1-08.
Files: `migrations/versions/<date>_0004_create_documents.py` (A3 columns; uniques per spec; btree `(namespace_id, collection_id)`; also the `storage_deletion` outbox table (D18): `namespace_id NOT NULL` with a foreign key and RLS, `storage_prefix`, `attempts`, `next_attempt_at`, `last_error`, and an index on `(next_attempt_at)`; RLS on all four tables), `qumind/core/documents/models.py`.
Tests first: up/down/up, RLS isolation per table (including `storage_deletion`).
Verify: GATE+I.

**P1-20a: Amend migration 0004: current content source (D25, D26).** `db-migration-specialist`. Depends on: P1-20. Must land before P1-21a, and before 0004 is pushed or merged.
Files: `migrations/versions/20261116_0004_create_documents.py` (edited in place, own `fix(db)` commit), `qumind/core/documents/models.py`. On `document_file`: add `origin text NOT NULL` with `CONSTRAINT ck_document_file_origin_valid CHECK (origin IN ('inline', 'upload', 'fetch'))` and a `DocumentFileOrigin` `StrEnum`; add `superseded_at timestamptz` (nullable; `NULL` = current); add `CREATE UNIQUE INDEX IF NOT EXISTS uq_document_file_namespace_id_document_id_current ON document_file (namespace_id, document_id) WHERE superseded_at IS NULL` (ORM: `Index(..., unique=True, postgresql_where=text("superseded_at IS NULL"))`). Keep `ix_document_file_namespace_id_document_id`, the `pending|stored` status CHECK, RLS, and grants unchanged. `downgrade()` is unchanged (it drops the table). Update the module docstring (D25, D26).
Tests first: up/down/up, the schema drift check, `test_document_file_allows_one_current_source_per_document` (second current row raises a unique violation), `test_document_file_allows_many_superseded_rows`, `test_document_file_rejects_unknown_origin`, plus the existing RLS isolation.
Verify: GATE+I.

**P1-21: core/documents: collections and document upsert semantics.** `python-coder`. Depends on: P1-20.
Files: `qumind/core/documents/{schemas.py,repo.py,service.py,errors.py,hashing.py}`. `PathSegment{key,title,sort_order}`. Upsert returns an outcome (A9 plus `reindex_queued`, D16), with the spec §6.4 rule 6 precedence. Stale `source_updated_at` is ignored. A metadata-only change doesn't re-index, unless the document is `failed` or `content_hash != indexed_content_hash`; then it re-queues, sets `pending`, and clears `index_error`. Size limits are enforced (`413`, D19). Writes go through the write fence (P1-10). Document and collection deletes are hard deletes, and in the same transaction they write exactly one `storage_deletion` row for the deleted document's or collection's storage prefix (D18, B10). Usage rows are never touched.
Tests first: `test_unchanged_content_hash_on_indexed_document_is_noop`, `test_metadata_change_does_not_request_reindex`, `test_same_content_on_failed_document_returns_reindex_queued`, `test_same_content_while_hash_differs_from_indexed_returns_reindex_queued`, `test_outcome_precedence`, `test_stale_put_on_failed_document_is_ignored`, `test_older_source_updated_at_is_ignored`, `test_oversized_document_rejected_with_413`, `test_delete_collection_hard_deletes_documents`, `test_delete_writes_storage_deletion_in_same_transaction`, `test_delete_keeps_usage_events`, plus isolation read, update, and delete (including the `storage_deletion` repo).
Verify: GATE+I.

**P1-22: FileStore.** `python-coder`. Depends on: P1-03.
Files: `qumind/core/documents/storage.py` (B10).
Tests first: `test_put_get_delete_roundtrip`, `test_delete_prefix_removes_only_that_namespace`, `test_delete_prefix_removes_only_that_document_or_collection`, `test_delete_missing_prefix_is_noop`, `test_storage_key_rejects_path_traversal`.
Verify: GATE.

**P1-21a: Inline content source and `PUT` field semantics (D25, D26, D27).** `python-coder`. Depends on: P1-20a, P1-21, P1-22.
Files: `qumind/core/documents/{service.py,repo.py,schemas.py,storage.py}`, their unit and integration tests.
- `DocumentService` takes a `FileStore`. `upsert_document` gains `client_app_id` (needed for the storage key, like `delete_document`). When the plan creates a document with content, or the outcome is `content_changed`, it writes the inline bytes under a new `file_id` **after** the fence, the collection lookup, and the document row lock (or insert), then calls one private helper, `_replace_source`, that sets `superseded_at = now()` on the current row and inserts the new row (`origin = inline`, `status = stored`, `mime_type` from `content_type`, `size_bytes`, `content_hash`). P1-29 reuses `_replace_source` for uploads. Stale, unchanged, `metadata_changed`, and `reindex_queued` outcomes write no object.
- `DocumentFileRepo` (every method takes `namespace_id`): `get_current(document_id)`, `supersede_current(document_id)`, `insert(...)`, `list_for_document(document_id)`.
- `DocumentUpsert` gains optional `content_type: Literal["text/markdown", "text/plain"]` (default `text/markdown`). D27: an explicit `"title": null` clears the title (use `model_fields_set`; `DocumentChanges` needs a clear-title flag, since `None` there means "leave alone"); explicit `null` for `content`, `path`, `metadata` fails validation (`422`). The same title rule applies to `CollectionUpsert`.
- `FileStore.get` raises a typed `StoredFileMissing` (a `QumindError`) instead of a bare `FileNotFoundError`, for P1-27.
- No compensating delete on rollback: an object written before a failed commit is unreferenced and goes with its prefix (plan *M1.4 design decisions*).
Tests first: `test_put_with_new_content_stores_inline_source_as_current`, `test_put_with_changed_content_supersedes_previous_source_and_keeps_it`, `test_unchanged_content_writes_no_object`, `test_stale_put_writes_no_object`, `test_metadata_only_put_keeps_current_source`, `test_document_content_hash_matches_current_source_hash`, `test_failed_object_write_rolls_back_rows`, `test_object_written_before_failed_commit_is_unreferenced`, `test_explicit_null_title_clears_title`, `test_omitted_title_leaves_title_unchanged`, `test_explicit_null_path_or_metadata_or_content_is_rejected`, `test_content_type_defaults_to_markdown`, `test_inline_object_written_after_write_fence_acquired` (a fake store and fence record call order; purge itself lands in P1-44), plus isolation read, update, and delete for `DocumentFileRepo`.
Verify: GATE+I.

**P1-23: Parsers: markdown, text, PDF.** `rag-engineer`. Depends on: P1-03, O3.
Files: `qumind/core/ingestion/parsers/{__init__.py,markdown.py,text.py,pdf.py}` (markdown-it-py; pypdfium2 via `to_thread`), `tests/fixtures/documents/` (synthetic English and Indonesian md, txt, and a small generated PDF).
Tests first: `test_markdown_yields_heading_tree`, `test_pdf_extracts_text_per_page`, `test_scanned_pdf_raises_no_extractable_text`, `test_unsupported_mime_rejected`.
Verify: GATE.

**P1-24: Structure-aware chunker.** `rag-engineer`. Depends on: P1-23.
Files: `qumind/core/ingestion/{chunker.py,tokens.py}` (B6). Splits on headings, then paragraphs; targets 300 to 800 tokens with overlap from config; keeps the heading trail and document path; enforces max chunks per document by raising `TooManyChunks` (never truncating), which P1-27 records as `index_error` code `too_many_chunks` (D19).
Tests first: `test_chunks_never_cross_top_level_headings`, `test_chunk_token_counts_within_bounds`, `test_overlap_applied`, `test_too_many_chunks_raises`, `test_indonesian_text_chunks_cleanly`.
Verify: GATE.

**P1-25: Migration 0005: chunk.** `db-migration-specialist`. Depends on: P1-20, O1 (dimension).
Files: `migrations/versions/<date>_0005_create_chunk.py` (`vector(1024)`, `embedding_model`, `collection_id`, `content_hash`, HNSW `vector_cosine_ops` with m and ef_construction at defaults, btree indexes, RLS), `qumind/core/documents/models.py` (chunk).
Tests first: up/down/up, RLS isolation, `test_filtered_vector_query_plan_applies_namespace_and_collection` (EXPLAIN), `test_selective_allow_list_still_returns_k_rows` (B19).
Verify: GATE+I.

**P1-26: Embedder dimension check and chunk persistence.** `rag-engineer`. Depends on: P1-16, P1-25.
Files: `qumind/core/llm/embedder.py` (B27; errors in `core/llm/errors.py`), chunk methods in `qumind/core/documents/repo.py` (batched `insert().values`). Includes the dimension check (B3).
Tests first: `test_dimension_mismatch_fails_fast`, `test_embedding_model_stored_on_every_row`, `test_bulk_insert_single_statement_per_batch`, plus isolation.
Verify: GATE+I.

**P1-27: Indexing orchestrator (without topics).** `python-coder` (with `rag-engineer` review). Depends on: P1-21a, P1-24, P1-26, P1-18.
Files: `qumind/core/ingestion/service.py`: `index_document(namespace_id, document_id, expected_hash)`. Parse, chunk, embed, write new chunks, atomic swap (B17), then status.
- A transaction-scoped advisory lock keyed on `document_id` serializes the plan read and the swap only; the build phase holds no transaction, so runs for the same version can overlap there (bounded by enqueue dedup, D28, in P1-28 and P1-41). A task is a no-op if `expected_hash` is already the `indexed_content_hash` or is no longer the `content_hash`. This makes D16 re-queues safe to repeat.
- **Source read (D25, D26).** A short fenced read transaction loads the document and its current `document_file` row (`DocumentFileRepo.get_current`) and applies the no-op checks. The bytes are read through `FileStore.get(storage_key)` **after** that transaction ends; no transaction stays open across file reads or model calls. One path for inline, uploaded, and fetched sources; the parser is picked by the row's `mime_type`. Objects are immutable, so the bytes for `expected_hash` stay readable even if a newer `PUT` lands meanwhile. The run checks `hash_bytes(data) == expected_hash`.
- `StoredFileMissing` or a hash mismatch: if the document's `content_hash` has moved on, the run is stale (no-op); otherwise `failed` with `index_error` code `source_unavailable`.
- The swap transaction takes the document row `FOR UPDATE`, re-checks the hashes, then inserts the new chunks, deletes other versions' chunks, and sets `indexed_content_hash` and `status`. If a newer `PUT` landed during the run (or another run already swapped this version in), it writes nothing and leaves `indexed_content_hash` and `status` alone. Holding the row lock during the bulk insert (up to `max_chunks_per_document` rows) is accepted (D28 review).
- Failures go to `failed` with `index_error` (`too_many_chunks` per D19, `source_unavailable` per D25), and the run removes any leftover chunks of the failed version (never the served one).
- **Failure classification (2026-11-16, spec §6.5).** `index_document(..., is_final_attempt: bool = True)`. `ModelUnavailable` propagates for queue retry unless `is_final_attempt`, then parks `failed` with `model_unavailable`. `ModelResponseInvalid`, `NonFiniteEmbedding`, parse errors, `TooManyChunks`, and `SourceUnavailable` park immediately. `ModelRequestRejected` parks for 400, 413, and 422, and propagates for 401, 403, and 404 (deployment fault; the document stays `pending`). `NamespacePurging` propagates and is terminal.
- Writes go through the write fence (P1-10), so a purge stops indexing.
- Usage is metered with `IndexingUsage(document_id, document_key, collection_key)` (D20, D22).

Tests first (integration): `test_unchanged_content_hash_makes_zero_embed_calls`, `test_previous_version_served_until_swap`, `test_stale_index_task_is_noop`, `test_duplicate_task_for_indexed_hash_is_noop`, `test_concurrent_runs_for_same_document_do_not_duplicate_chunks`, `test_parse_failure_marks_document_failed`, `test_too_many_chunks_marks_failed_without_truncation`, `test_failed_run_leaves_no_partial_chunks`, `test_reindex_after_failure_succeeds`, `test_indexing_aborts_when_namespace_purging`, `test_indexes_bytes_of_current_source_by_mime_type` (inline markdown, inline text, and an uploaded-file row through the same path), `test_newer_put_during_run_discards_run_at_swap`, `test_missing_source_object_marks_failed_source_unavailable`, `test_source_hash_mismatch_marks_failed_source_unavailable`, `test_missing_object_for_superseded_hash_is_noop`, `test_no_transaction_held_during_embed_calls`, `test_model_unavailable_propagates_before_final_attempt`, `test_model_unavailable_on_final_attempt_marks_failed`, `test_rejected_request_400_413_422_marks_failed`, `test_rejected_request_401_403_404_propagates_without_marking`, `test_invalid_embedding_response_marks_failed`.
Verify: GATE+I.

**P1-28: Collection and document routes (inline content).** `python-coder`. Depends on: P1-21a, P1-27.
Files: `qumind/api/v1/{collections.py,documents.py}`, `qumind/core/jobs/queue.py` (`TaskQueue` Protocol plus `InMemoryTaskQueue`, which tests use), OpenAPI snapshot.
- **Enqueue dedup (D28).** `TaskQueue.enqueue` takes an optional `job_id` and reports whether the task was accepted; an enqueue whose `job_id` is queued or running is dropped. Completion (success or failure) releases the ID. `InMemoryTaskQueue` implements the same rule. Index tasks always use `job_id = index:{document_id}:{content_hash}` (a small helper in `core/ingestion` or `core/jobs`, not built in routes). A dropped duplicate still returns the service's `outcome` (for example `reindex_queued`); the client-visible contract doesn't change.
The `outcome` enum includes `reindex_queued` and is documented as extensible (D16). `DELETE` routes enqueue the stored-file cleanup task after commit (D18). Routes stay thin: they pass `content` (a string), `content_type`, and `client_app_id` to the service, which does the hashing, size check, and object write (D25). The route documents the optional `content_type` and the D27 omitted vs `null` rules in the field descriptions. The `index_error.code` values (`too_many_chunks`, `source_unavailable`, ...) are documented as extensible.
Tests first: `test_put_document_enqueues_index_once`, `test_put_unchanged_document_returns_unchanged`, `test_put_failed_document_with_same_content_reenqueues_and_returns_reindex_queued`, `test_document_in_other_namespace_returns_404`, `test_delete_document_hard_deletes_chunks`, `test_delete_document_enqueues_file_cleanup_after_commit`, `test_put_document_null_title_clears_title`, `test_put_document_null_path_returns_422`, `test_put_document_unknown_content_type_returns_422`, `test_put_document_rolled_back_request_enqueues_nothing`, `test_in_memory_queue_drops_duplicate_job_id_while_pending`, `test_in_memory_queue_accepts_job_id_again_after_completion`, `test_concurrent_puts_for_pending_document_enqueue_one_index_task`, snapshot.
Verify: GATE+I and snapshot check.

**P1-29: File upload.** `python-coder`. Depends on: P1-21a, P1-22, P1-28.
Files: `qumind/api/v1/files.py` (multipart), service methods in `core/documents` (A10), mime allow-list, a configured `max_file_bytes` in `core/config.py`, and the D18 cleanup step `delete_stored_files(namespace_id, storage_deletion_id)` in `core/documents/service.py`. The cleanup step deletes the prefix, then deletes the outbox row. It is idempotent, and on failure it bumps `attempts` and `next_attempt_at`. `attach_file` (service, not route) hashes the bytes, checks the size, and uses the same `_replace_source` path as inline content (P1-21a): fence, document row lock, object write, then supersede and insert (`origin = upload`, `status = stored`) in one transaction, with the same rule for a failure after the write. Replacing the content source (a new file, or inline `content` replacing a file) keeps the previous original file and its `document_file` row, with `superseded_at` set (D21, D26). Only a document or collection delete (through its prefix) or a purge removes it. An upload whose hash equals the current source's hash is `unchanged` and writes nothing.
Tests first: `test_upload_pdf_stores_file_and_enqueues_index`, `test_upload_over_limit_returns_413`, `test_unsupported_type_returns_415`, `test_malformed_multipart_returns_400`, `test_delete_document_removes_stored_files`, `test_delete_collection_removes_stored_files`, `test_file_cleanup_is_idempotent`, `test_file_cleanup_failure_keeps_outbox_row_for_retry`, `test_replacing_file_keeps_previous_original`, `test_delete_document_removes_replaced_files_too`, `test_upload_supersedes_inline_source`, `test_inline_put_supersedes_uploaded_file_and_keeps_it`, `test_concurrent_attach_leaves_exactly_one_current_source`, `test_upload_with_same_hash_as_current_writes_nothing`.
Verify: GATE+I and snapshot check.

**P1-30: HTTPS file fetch (SSRF-safe).** Split into P1-30a to P1-30f (architect, 2026-11-16; spec D29, D30; see *P1-30 design decisions* above). P1-30b to P1-30f need D29 and D30 confirmed (O15 to O21); P1-30a does not. Run `qa-gatekeeper` after each; `qumind-architect` reviews P1-30c (security-critical) before P1-30d starts.
P1-29 notes (2026-11-16, QA): (1) first step of P1-30: split `core/documents/service.py` (588 lines) by moving `CleanupOutcome`, `cleanup_backoff`, `delete_stored_files` and the store Protocols into `core/documents/cleanup.py` (and a protocols module). (2) A file route requires an existing document (`PUT` without content first, then upload, 404 otherwise); the fetch route follows the same rule. (3) Upload media type is strict (the part's `Content-Type` against the parser allow-list, no extension fallback); revisit if a client needs `application/octet-stream`.

**P1-30a: Split `core/documents/service.py` (pure refactor).** `python-coder`. Depends on: P1-29.
Files: new `qumind/core/documents/{protocols.py,planning.py,cleanup.py}`; `service.py` keeps `DocumentService`; `qumind/core/ingestion/commands.py` calls `StoredFileCleanup.delete_stored_files`; app and test wiring. No behavior change and no new tests: existing tests move or change only their imports. `service.py` ends under 400 lines. Own `refactor(documents)` commit.
Verify: GATE+I (identical test count before and after).

**P1-30b: Migration 0006: fetch sources on `document_file` (D29).** `db-migration-specialist`. Depends on: P1-30a, O15, O19.
Files: `migrations/versions/20261116_0006_document_file_fetch_source.py` (revision `0006`, down `0005`), `qumind/core/documents/models.py` (`source_url`, nullable `content_hash`/`size_bytes`/`mime_type`, `DocumentFileStatus.FAILED`, the new CHECKs, no status `server_default`). Schema as in *P1-30 design decisions*. `downgrade()` drops the new CHECKs and `source_url`, restores the old status CHECK, default, and `NOT NULL`s; it fails loudly if fetch rows exist (FORCE RLS hides them from a context-free delete; downgrade is for empty databases). Fix the "0007" comments in `qumind/core/metering/models.py`, `tests/integration/db/test_usage_event.py`, and the 0003 docstring to "0008" in a separate `chore` commit. Typing fallout (`mime_type: str | None`) in `core/ingestion/service.py` `_plan` is part of this task.
Tests first: up/down/up, the schema drift check, `test_fetch_row_requires_source_url`, `test_non_fetch_row_rejects_source_url`, `test_inline_or_upload_row_must_be_stored`, `test_stored_row_requires_hash_size_and_mime`, `test_pending_or_failed_row_rejects_hash_size_and_mime`, `test_failed_status_allowed_only_for_fetch`, `test_source_url_must_be_https_and_bounded`, `test_pending_fetch_row_counts_as_the_current_source` (a second current row raises a unique violation), `test_status_has_no_default`, `test_existing_stored_rows_survive_upgrade`, plus the existing RLS isolation.
Verify: GATE+I.

**P1-30c: Egress guard `core/net` (D30).** `python-coder`. Depends on: P1-03, O20, O21. Can run in parallel with P1-30b.
Files: `qumind/core/net/{__init__.py,policy.py,urls.py,transport.py,errors.py}`; `FetchSettings` in `qumind/core/config.py` (`QUMIND_FETCH__*`: `allowed_ports` [443], `deny_cidrs` [], `allowed_hosts` [] (empty = any), `connect_timeout_s` 5, `read_timeout_s` 30, `total_timeout_s` 120, `max_redirects` 3, `max_concurrency` 4, `user_agent` `Qumind-Fetch/1`); `tests/arch_rules.py` (`net` in layer 0); `tests/fakes/network.py` (a `ScriptedNetworkBackend` keyed by dialed IP literal, built on `httpcore.AsyncMockStream`, recording `connect_tcp` and `start_tls` arguments, and a `FakeResolver` with per-call scripted answers); `uv add "httpcore>=1.0,<2"`. Confirm the httpcore backend and pool APIs against current docs first. `AddressPolicy.is_allowed(ip)`, `validate_url(raw, policy) -> httpx.URL` (normalizes, strips the fragment), `GuardedNetworkBackend`, `guarded_transport(settings, *, resolver, policy, inner_backend=None)`. Errors: `EgressBlocked` (no address, port, or reason in the client-safe message) and `InvalidEgressUrl` (reason enum). No logging of full URLs anywhere in the module.
Tests first (unit, no network):
- `test_address_policy_blocks` parametrized: `127.0.0.1`, `127.255.255.254`, `10.0.0.1`, `172.16.0.1`, `192.168.1.1`, `169.254.169.254`, `169.254.0.1`, `100.64.0.1`, `100.100.100.200`, `0.0.0.0`, `255.255.255.255`, `224.0.0.1`, `239.255.255.250`, `240.0.0.1`, `192.0.0.192`, `198.18.0.1`, `192.0.2.1`, `168.63.129.16`, `::`, `::1`, `fe80::1`, `fc00::1`, `fd00:ec2::254`, `ff02::1`, `::ffff:127.0.0.1`, `::ffff:10.0.0.1`, `64:ff9b::a00:1`, `2002:7f00:1::`, `2001:db8::1`, `2001::1`.
- `test_address_policy_allows_public_unicast` (`8.8.8.8`, `1.1.1.1`, `2606:4700:4700::1111`); `test_configured_deny_cidr_blocks_public_address`.
- `test_validate_url_rejects` parametrized: `http://`, `ftp://`, `file:///etc/passwd`, `data:`, `gopher://`, no host, `https://user:pass@host/`, `https://host:8443/`, `https://127.0.0.1/`, `https://[::1]/`, `https://2130706433/`, `https://0177.0.0.1/`, `https://0x7f.1/`, `https://localhost/`, over 2048 characters, control characters or spaces; `test_validate_url_accepts_explicit_443_and_strips_fragment`.
- `test_connects_to_validated_ip_literal_not_hostname`, `test_rejects_when_any_resolved_address_is_blocked` (mixed public and private answers), `test_dns_rebinding_second_resolution_is_blocked` (resolver answers public, then private: the second connection never dials the private address), `test_tls_server_hostname_is_original_host`, `test_disallowed_port_blocked_at_connect`, `test_peer_address_rechecked_after_connect`, `test_proxy_environment_variables_ignored` (`HTTPS_PROXY`/`ALL_PROXY` set via `monkeypatch`; the dialed address is still the target's), `test_guarded_transport_uses_guard_end_to_end` (the real transport class, fake resolver answering `127.0.0.1`, raises `EgressBlocked`; guards against an httpx/httpcore upgrade bypassing the backend), `test_allowed_hosts_list_restricts_when_set`.
Verify: GATE, then `qumind-architect` review.

**P1-30d: URL fetcher (`core/ingestion/fetcher.py`).** `python-coder`. Depends on: P1-30c, O18.
Files: `qumind/core/ingestion/fetcher.py` (`UrlFetcher.fetch(url) -> FetchedFile(data, media_type)`), fetch errors in `qumind/core/ingestion/errors.py` (`FetchBlocked` code `fetch_blocked`, `FetchFailed` code `fetch_failed` with `data.reason` and optional `data.http_status`, `FetchTransient` carrying the reason it would park with; reuse `FileTooLarge`, `EmptyFile`, `UnsupportedMediaType`). Behavior: manual redirects (301, 302, 303, 307, 308; `Location` resolved against the current URL; each hop through `validate_url` and the guard; at most `max_redirects`); only `200` is success; headers sent are `User-Agent`, `Accept: */*`, `Accept-Encoding: identity`, nothing else on any hop; any `Content-Encoding` other than `identity` fails; `Content-Length` over `max_file_bytes` fails before reading; the body streams with `aiter_raw` and aborts at `max_file_bytes + 1`; `Content-Type` through `resolve_media_type`; empty body fails; `asyncio.timeout(total_timeout_s)` around the whole fetch; every response is closed. Logs carry the host only.
Tests first (unit, scripted backend, no network): `test_http_url_rejected`, `test_private_ip_rejected`, `test_redirect_to_private_rejected`, `test_redirect_to_http_rejected`, `test_redirect_to_disallowed_port_rejected`, `test_redirect_chain_over_limit_fails_too_many_redirects`, `test_cross_host_redirect_to_public_host_followed`, `test_relative_location_resolved_against_current_url`, `test_redirect_without_location_fails`, `test_stream_exceeding_cap_aborts` (chunked, no `Content-Length`; stops reading after the cap), `test_content_length_over_cap_fails_before_body`, `test_compressed_response_rejected`, `test_unsupported_content_type_fails`, `test_octet_stream_rejected`, `test_empty_body_fails`, `test_total_deadline_aborts_slow_drip` (a stream that never completes, with a tiny deadline; no sleeps), `test_transient_statuses_raise_fetch_transient` (408, 429, 500, 502, 503, 504), `test_permanent_statuses_raise_fetch_failed` (400, 401, 403, 404, 410), `test_only_fixed_headers_sent_on_every_hop` (no cookie from hop 1 on hop 2, no auth), `test_full_url_never_logged` (captured structlog has the host and no path or query).
Verify: GATE.

**P1-30e: Fetch request, fetch task, and follow-ups (D29).** `python-coder`. Depends on: P1-30b, P1-30d, O15, O17.
Files: `qumind/core/documents/{sources.py,planning.py,schemas.py,repo.py,service.py}` (`ContentSources`; `DocumentService.request_fetch`; `DocumentChanges.clear_content_hash`; `DocumentFileRepo.get_for_update(file_id)`, `mark_stored`, `mark_failed`, `reset_to_pending`; the follow-up type), `qumind/core/ingestion/{source_fetch.py,tasks.py,commands.py}` (`SourceFetchService.fetch_source(namespace_id, file_id, *, is_final_attempt=True) -> FetchResult` with outcomes `stored`, `failed`, `stale`, `missing`, `already_done`; `FETCH_FILE_TASK = "fetch_file"`, `fetch_job_id(file_id) = "fetch:{file_id}"`, `fetch_task_args`; `DocumentCommands.request_fetch` and follow-up enqueueing). Every repo method takes `namespace_id`; every transaction opens through the write fence.
Tests first (integration unless noted): `test_fetch_request_records_pending_current_source_and_clears_content_hash`, `test_fetch_request_requires_existing_document`, `test_fetch_request_on_frozen_namespace_is_accepted`, `test_repost_same_url_while_pending_coalesces`, `test_repost_after_stored_creates_new_fetch`, `test_fetch_success_stores_object_marks_stored_and_enqueues_index`, `test_fetched_once_duplicate_task_is_already_done` (one download), `test_fetch_for_superseded_source_downloads_nothing`, `test_inline_put_during_pending_fetch_supersedes_it`, `test_upload_during_pending_fetch_supersedes_it`, `test_superseded_during_download_writes_no_row_change`, `test_document_deleted_during_download_writes_no_object`, `test_fetch_failure_marks_document_failed_and_keeps_serving_previous_version`, `test_fetch_blocked_parks_without_retry`, `test_transient_failure_propagates_until_final_attempt`, `test_transient_failure_on_final_attempt_parks_fetch_failed`, `test_metadata_put_on_failed_fetch_requeues_fetch`, `test_metadata_put_on_pending_fetch_reenqueues_fetch_with_same_job_id`, `test_index_task_while_fetch_pending_is_stale_and_keeps_status`, `test_fetched_bytes_equal_to_indexed_version_heal_without_embedding`, `test_fetch_aborts_when_namespace_purging`, `test_index_error_never_contains_url`, `test_fetch_task_with_other_namespace_file_id_is_missing` (isolation), plus isolation read, update, and delete for the new `DocumentFileRepo` methods; unit: `test_plan_upsert_returns_fetch_follow_up_for_failed_fetch_source`.
Verify: GATE+I.

**P1-30f: Fetch route.** `python-coder`. Depends on: P1-30e, O16, O18.
Files: `qumind/api/v1/files.py` (`POST /{document}/files/fetch`, body `FetchFileRequest{url}` with `extra="forbid"`, `max_length=2048`, field description and example), `DocumentOutcome.FETCH_QUEUED` documented as extensible, `api/errors.py` mapping for `invalid_fetch_url` (`422`), OpenAPI snapshot. Route description: purpose, auth, namespace rules (frozen accepted, other client app `404`), side effects (fetched once by the worker; the URL is stored and never returned), the `index_error` codes a client may see later, and errors `400`, `401`, `404`, `409 namespace_purging`, `413 payload_too_large`, `422 validation_error | invalid_fetch_url`, `500`.
Tests first: `test_fetch_route_returns_fetch_queued_and_enqueues_fetch_once`, `test_fetch_route_http_url_returns_422_invalid_fetch_url`, `test_fetch_route_private_ip_literal_returns_422`, `test_fetch_route_unknown_document_returns_404`, `test_fetch_route_other_namespace_returns_404`, `test_fetch_route_extra_field_returns_422`, `test_fetch_route_rolled_back_request_enqueues_nothing`, snapshot.
Verify: GATE+I and snapshot check.

### M1.5 Topics

**P1-31: Migration 0007: topic, topic_alias, topic_chunk.** (Renumbered from 0006 by P1-30b.) `db-migration-specialist`. Depends on: P1-25.
Files: `migrations/versions/<date>_0007_create_topics.py` (HNSW on `topic.embedding`, `embedding_model`, RLS on all three, index `(namespace_id, collection_id)`), `qumind/core/topics/models.py`.
Tests first: up/down/up, RLS isolation per table.
Verify: GATE+I.

**P1-32: Topic extraction.** `rag-engineer`. Depends on: P1-16, P1-19, P1-31.
Files: `qumind/core/topics/{extractor.py,schemas.py}`, `qumind/core/topics/prompts/extract_topics.v1.md.j2` (generic vocabulary), fake responder for `topic_extractor`. Windowing per B20. Returns 3 to 10 topics; out-of-range `chunk_ordinals` are dropped.
Tests first: `test_extractor_returns_3_to_10_topics`, `test_invalid_chunk_ordinals_dropped`, `test_long_document_windowed_and_merged`, `test_prompt_has_no_product_vocabulary` (covered by P1-02).
Verify: GATE.

**P1-33: Topic merge and aliases.** `rag-engineer`. Depends on: P1-32.
Files: `qumind/core/topics/{repo.py,service.py,errors.py}`. Nearest canonical topic within namespace and collection, threshold from config, advisory lock per collection, weights in `topic_chunk`, `document_count` upkeep, alias chains collapsed, `resolve_topic_ids()`.
Tests first: `test_same_concept_in_two_documents_merges`, `test_distinct_concepts_stay_separate`, `test_alias_resolves_to_canonical`, `test_alias_chain_collapses_on_second_merge`, `test_concurrent_indexing_creates_no_duplicate_topics`, plus isolation read, update, and delete.
Verify: GATE+I.

**P1-34: Wire topics into indexing; topic and status routes.** `python-coder`. Depends on: P1-27, P1-33.
Files: `qumind/core/ingestion/service.py` (topic step plus cleanup on swap and delete), `qumind/api/v1/topics.py` (`GET topics`, cursor pagination, canonical only, hides `document_count = 0` per A12), `GET .../status`, OpenAPI snapshot.
Tests first: `test_reindex_removes_old_topic_links`, `test_topics_endpoint_returns_canonical_ids_only`, `test_topics_pagination_cursor`, `test_collection_status_counts`.
Verify: GATE+I and snapshot check.

### M1.6 Retrieval

**P1-35: Retrieval base and `full_scope`.** `rag-engineer`. Depends on: P1-27.
Files: `qumind/core/retrieval/{schemas.py,repo.py,full_scope.py,budget.py,errors.py}`. `RetrievalScope{namespace_id, collection_ids, path_prefix?, embedding_model}`; collections are validated in the namespace and the list is never widened. Output is `RetrievedContext`. Path ordering uses `sort_order` and then ordinal.
Tests first: `test_full_scope_respects_allow_list`, `test_full_scope_orders_by_path_then_ordinal`, `test_full_scope_signals_scope_too_large`, `test_path_prefix_filters_every_listed_collection`, `test_only_indexed_version_chunks_returned`, plus isolation.
Verify: GATE+I.

**P1-36: `coverage` strategy and automatic selection.** `rag-engineer`. Depends on: P1-34, P1-35.
Files: `qumind/core/retrieval/{coverage.py,planner.py}`. Proportional budget with a minimum per group, topic rotation against `recent_topic_ids`, best chunks per topic by weight, A13 overflow handling. `planner.plan_scope_retrieval()` picks `full_scope` if it fits and `coverage` otherwise.
Tests first: `test_coverage_includes_every_top_level_group`, `test_coverage_rotates_away_from_recent_topics`, `test_coverage_falls_back_when_all_topics_recent`, `test_coverage_reports_uncovered_groups_when_overflowing`, `test_coverage_respects_allow_list_and_budget`, `test_planner_selects_full_scope_when_fits`.
Verify: GATE+I and EVAL (once P1-47 exists, record before and after).

**P1-37: `targeted` strategy.** `rag-engineer`. Depends on: P1-33, P1-35.
Files: `qumind/core/retrieval/targeted.py`. Resolves aliases; drops topics outside the namespace or allow-list (A12); combines linked chunks with vector search using the topic embedding (filters in the same statement, iterative scan per B19, active `embedding_model`); dedupes; fits the budget.
Tests first: `test_targeted_returns_only_linked_or_near_chunks`, `test_targeted_respects_allow_list`, `test_targeted_resolves_aliases`, `test_topic_from_other_namespace_treated_as_unknown`, `test_targeted_never_mixes_embedding_models`.
Verify: GATE+I.

### M1.7 Jobs, worker, webhooks, purge

**P1-38: Migration 0008: job, webhook_delivery, sweeper functions.** (Renumbered from 0007 by P1-30b.) `db-migration-specialist`. Depends on: P1-17.
Files: `migrations/versions/<date>_0008_create_jobs.py`, `qumind/core/jobs/models.py`. Contents:
- `UNIQUE (client_app_id, idempotency_key)` and a `request_fingerprint` column for A6.
- `status` includes the internal `cancelled` (D17).
- The `usage_event.job_id → job.id` foreign key (D20, deferred from 0003).
- RLS.
- `SECURITY DEFINER` functions per B16, including due `storage_deletion` rows (D18) and documents `pending` longer than a configured age (D28; returns `(id, namespace_id)` only, skips `purging` namespaces), with `search_path` pinned. P1-30 note (D29): the stale-pending function returns only documents that have work to do: `content_hash IS NOT NULL`, or a current `document_file` row with `origin = 'fetch'` and `status = 'pending'`. A document created without content stays `pending` and must not be swept forever.

Tests first: up/down/up, RLS isolation, `test_sweeper_function_returns_only_ids_and_namespace_ids`, `test_stale_pending_documents_function_skips_recent_and_purging`, `test_usage_event_job_fk_enforced`.
Verify: GATE+I.

**P1-39: Pipeline contract and registry.** `python-coder`. Depends on: P1-16, P1-35.
Files: `qumind/core/jobs/{pipeline.py,registry.py}` (B11, A7), `tests/fakes/echo_pipeline.py` (B22). `PipelineContext` carries namespace_id, job_id, gateway, retrieval, recorder, a logger, and `checkpoint()`. Pipelines call `checkpoint()` at step boundaries; it raises `JobCancelled` when the namespace is `purging` (D17).
Tests first: `test_registry_loads_entry_points`, `test_duplicate_pipeline_name_rejected`, `test_echo_pipeline_runs_with_context`, `test_checkpoint_raises_when_namespace_purging`.
Verify: GATE.

**P1-40: Job service.** `python-coder`. Depends on: P1-38, P1-39, P1-10.
Files: `qumind/core/jobs/{schemas.py,repo.py,service.py,errors.py}`. Submit applies `require_active`, input validation through the registry, `prevalidate`, and the idempotency rules from A6. Value-level limit violations return `422 invalid_job_input` (D19). State transitions and attempts are tracked, including `queued|running → cancelled`, the only write the fence allows while `purging` (D17). Every job write goes through the write fence (P1-10).
Tests first: `test_same_idempotency_key_returns_same_job`, `test_same_key_other_namespace_conflicts`, `test_same_key_different_body_conflicts`, `test_frozen_namespace_rejects_new_jobs`, `test_invalid_transition_rejected`, `test_job_write_rejected_when_namespace_purging`, `test_cancel_allowed_when_namespace_purging`, plus isolation read, update, and delete.
Verify: GATE+I.

**P1-41: arq adapter and worker entrypoint.** `python-coder`. Depends on: P1-40, P1-27. Check B1 before adding the dependency.
P1-28 note (2026-11-16): `build_app` wires a placeholder `InMemoryTaskQueue`, so index and cleanup tasks are not delivered in a real deployment until this task replaces it with the arq queue (`build_app` and the worker must share it). `DocumentCommands._enqueue` logs `enqueue_failed` on `QueueUnavailable` and does not raise, so the arq adapter must map its enqueue errors to `QueueUnavailable`. The stack is not production-ready before this task.
Files: `qumind/core/jobs/arq_queue.py`, `qumind/worker/{main.py,tasks.py}` (thin: `index_document`, `fetch_file`, `delete_stored_files`, `run_job`, `deliver_webhook`, `purge_namespace`, `sweep`). Messages carry `namespace_id`. Details:
- `run_job`: up to 3 attempts on transient errors, then `model_unavailable`. Runtime `content_not_ready` check.
- A configured per-attempt job timeout (`QUMIND_JOB_TIMEOUT_S`) defines the running attempt's lease (D17).
- `core.jobs` checks the namespace status before each attempt and before writing output. On `purging` it marks the job `cancelled` and sends no webhook.
- The sweeper skips `purging` namespaces and re-enqueues due `storage_deletion` rows, and documents left `pending` past the configured age (D28), reading `content_hash` in the item's RLS context and enqueueing with the deterministic index job ID.
- **Index task (D28, spec §6.5).** The arq adapter maps `job_id` to `_job_id`. Index tasks are registered with `keep_result=0`, because arq also refuses an enqueue while a retained result exists for the ID, which would drop a D16 re-queue after a failure; confirm this against current arq docs before relying on it. The task passes `is_final_attempt` (same attempt limit as `run_job`) and retries only on `ModelUnavailable`. `NamespacePurging` is terminal: no retry, no write. `ModelRequestRejected` for 401, 403, or 404 fails the task without retry and logs an error (the sweeper re-enqueues the still-`pending` document later).
- **Startup probe (B3).** The embedding-dimension check at worker startup uses a log-only usage recorder (no namespace to meter against).
- **Fetch task (D29, P1-30e).** `fetch_file` calls `SourceFetchService.fetch_source(namespace_id, file_id, is_final_attempt=...)`. Job ID `fetch:{file_id}` mapped to `_job_id`, `keep_result=0` (same reason as the index task). Retries only on `FetchTransient` (same attempt limit as `run_job`); `NamespacePurging` is terminal. The sweeper's stale-pending branch reads the document in the item's RLS context: `content_hash` set → index job ID; current source a `pending` fetch → `fetch:{file_id}`; otherwise nothing. Per-process fetch concurrency is capped by `QUMIND_FETCH__MAX_CONCURRENCY`.

Tests first (integration, Redis testcontainer): `test_run_job_succeeds_and_records_output`, `test_transient_failures_retry_then_model_unavailable`, `test_job_on_unindexed_collection_fails_content_not_ready`, `test_sweeper_requeues_stale_queued_jobs`, `test_sweeper_requeues_due_storage_deletions`, `test_attempt_past_lease_is_treated_as_stopped`, `test_duplicate_index_enqueue_while_queued_or_running_is_dropped` (concurrent enqueues of one version run one task and make one embed call), `test_index_reenqueue_after_failed_run_is_accepted`, `test_sweeper_reenqueues_stale_pending_documents`, `test_index_task_retries_model_unavailable_then_marks_failed`, `test_index_task_namespace_purging_is_not_retried`, `test_startup_probe_logs_usage_without_usage_event_row`.
Verify: GATE+I.

**P1-42: Job routes.** `python-coder`. Depends on: P1-41.
Files: `qumind/api/v1/jobs.py`. `POST` returns `202 {job_id}` or `200` for a duplicate; the request body is a discriminated union on `pipeline` built from the registry. `GET` returns status, output or error, and the usage summary. OpenAPI snapshot.
Tests first: `test_post_job_returns_202_then_200_on_duplicate`, `test_get_job_in_other_namespace_returns_404`, `test_frozen_namespace_post_returns_409_namespace_frozen`, snapshot.
Verify: GATE+I and snapshot check.

**P1-43: Webhooks.** `python-coder`. Depends on: P1-41, P1-09.
Files: `qumind/core/jobs/{webhooks.py,webhook_schemas.py}` (A5 versioned models, HMAC over `timestamp + "." + body`, `delivery_id`), retries with backoff, `webhook_delivery` rows, sweeper for due deliveries, skipped when no URL is set, HTTPS URL required in production. Delivery goes through the `core/net` egress guard from P1-30c (D30), resolved and validated at send time, never through a plain `httpx` client. Whether webhooks may target a non-443 port or plain HTTP outside production is decided here, as a separate guard policy instance, not by loosening the fetch policy.
Tests first: `test_signature_verifies_with_client_secret`, `test_receiver_rejects_older_than_5_minutes` (via `time-machine`), `test_delivery_retries_with_backoff_then_gives_up`, `test_payload_matches_v1_schema_snapshot`, `test_no_webhook_url_skips_delivery`.
Verify: GATE+I.

**P1-44: Namespace purge.** `python-coder` (with `db-migration-specialist` review). Depends on: P1-41, P1-22, O11.
Files: `DELETE /v1/namespaces/{ns}` in `qumind/api/v1/namespaces.py`; purge service in `qumind/core/tenancy/service.py`. No migration (`purging` exists since 0002). The purge sequence follows spec §6.13 (D15, D17):
1. Set `purging`; the namespace returns `404` and new work is rejected.
2. Cancel queued jobs and drop pending webhook deliveries.
3. Wait until no job is `running`, bounded by each attempt's lease.
4. Delete phase, as the admin role with explicit `namespace_id` filters: one transaction takes `FOR UPDATE` on the namespace row and hard-deletes every namespaced row in foreign-key order (usage before jobs). Then delete the file prefix (idempotent). Then delete the namespace row.
5. Resume from `purging` after a crash.

Tests first: `test_purge_deletes_all_rows_and_files`, `test_purge_leaves_other_namespaces_untouched`, `test_purged_namespace_returns_404`, `test_put_during_purge_returns_409_namespace_purging`, `test_queued_jobs_cancelled_without_webhook`, `test_running_job_stops_at_step_boundary_without_webhook`, `test_purge_waits_for_running_jobs_bounded_by_lease`, `test_no_namespaced_row_lands_after_delete_phase_starts` (concurrent writer blocked on the fence, then aborts), `test_purge_resumes_after_crash_between_steps`.
Verify: GATE+I and snapshot check.

**P1-45: Rate limiting.** `python-coder`. Depends on: P1-11, P1-41.
Files: `qumind/api/ratelimit.py` (Redis fixed window per client app, configurable; `429` plus `Retry-After`, A8).
Tests first: `test_requests_over_limit_return_429_with_retry_after`, `test_limits_are_per_client_app`.
Verify: GATE+I.

### M1.8 Harness, evals, operations

**P1-46: CLI harness: ingest and retrieve.** `python-coder`. Depends on: P1-36, P1-37.
Files: `qumind/cli/{harness.py,inline_queue.py}`, `samples/` (synthetic English and Indonesian). `ingest ./samples` creates or uses a local dev client app and namespace and indexes in process. `retrieve --strategy coverage|targeted` prints the context, for debugging.
Tests first (integration): `test_cli_ingest_indexes_samples_against_fake_server`, `test_cli_retrieve_prints_chunk_ids`.
Verify: GATE+I, then a manual run: `uv run python -m tests.fakes.model_server & uv run qumind-cli ingest ./samples`.

**P1-47: Eval runner and retrieval suite.** `rag-engineer`. Depends on: P1-46.
Files: `evals/{__init__.py,run.py,metrics.py,suites/smoke.py,suites/full.py}`, `evals/data/synthetic/{en,id}/` (synthetic only), `evals/baselines/smoke.json`. Phase 1 metrics: coverage evenness (normalized entropy across groups), targeted recall at budget, topic-merge purity against labelled concept clusters, index latency, and tokens per document. `--models fake|local` option.
Tests first: `test_metrics_coverage_evenness_known_values`, `test_runner_fails_when_below_baseline_tolerance`.
Verify: GATE and EVAL.

**P1-48: Container image and full CI.** `devops-ci`. Depends on: P1-42, P1-47.
Files: `Dockerfile` (multi-stage, non-root, `uv sync --frozen --no-dev`, base image digest-pinned), compose `api` and `worker` services, `.github/workflows/ci.yaml` additions: integration (testcontainers), migration up/down/up, OpenAPI diff, EVAL smoke against the fakes, combined coverage (B23).
Verify: `docker build .`, `docker compose up -d && curl -fsS localhost:8000/readyz`, CI green.

**P1-49: Observability.** `python-coder`. Depends on: P1-41.
Files: `qumind/core/observability.py` (OTel setup, off by default; FastAPI, httpx, and SQLAlchemy instrumentation; queue-depth gauge), logging bound with `job_id` and `namespace_id`.
Tests first: `test_no_document_text_logged_at_info`, `test_tracing_disabled_by_default`, `test_queue_depth_metric_reported`.
Verify: GATE.

**P1-50: Phase 1 exit verification.** `qa-gatekeeper`, then `qumind-architect` review. Depends on: all of the above.
Files: `tests/integration/test_e2e_phase1.py` (exit criterion 6).
Verify: GATE+I, combined coverage, EVAL, the `qa-gatekeeper` checklist, the vocabulary grep, and an isolation-test inventory. The architect reviews `git diff main...HEAD` and checks the spec.

---

## 6. Phase 2 tasks (`assessment`)

P2-01 to P2-07 can start once **M1.3 and M1.6** are done. They don't need webhooks. P2-08 and later need M1.7.

**P2-01: Assessment schemas.** `rag-engineer`. Depends on: P1-39.
Files: `qumind/pipelines/assessment/{__init__.py,config.py,schemas.py}`. `config.py` holds `AssessmentSettings` (on the core settings base, env prefix `QUMIND_ASSESSMENT_`) with `max_question_count` (default 50, D23) and the other assessment-only tunables (dedup threshold, minimum survivor share, regeneration rounds). Input with limits (A11), where `question_count` above `max_question_count` fails input validation (`422 invalid_job_input`); output as a discriminated union per `question_type` with the answer-key shapes from spec §6.8; `shortfall`; `prompt_version`; `usage`.
Tests first: `test_multiple_choice_requires_exactly_one_correct_choice`, `test_options_between_2_and_6`, `test_fill_in_the_blank_requires_single_blank_marker`, `test_question_count_over_max_rejected`, `test_max_question_count_defaults_to_50_and_reads_assessment_env`, `test_output_requires_topic_and_source_ids`.
Verify: GATE.

**P2-02: Assessment retrieval planning.** `rag-engineer`. Depends on: P2-01, P1-36, P1-37.
Files: `qumind/pipelines/assessment/retrieval.py` (scope mapping: `collection` and `path_prefix` go to the core planner, `topics` goes to `targeted`) and `prevalidate` (A7, A12).
Tests first: `test_collection_scope_uses_planner`, `test_topics_scope_uses_targeted`, `test_all_unknown_topics_fail_invalid_job_input`.
Verify: GATE+I.

**P2-03: Generation.** `rag-engineer`. Depends on: P2-02, P1-19.
Files: `qumind/pipelines/assessment/{generate.py,prompts/generate_questions.v1.md.j2,prompts/manifest.yaml}` (B25, B26). Distributes `question_count` across groups, topics, and types. `language: auto` means the sources' language, stated explicitly in the prompt. Explanations are optional. The envelope is strict and items are lenient (B21). Includes a fake `generator` responder.
Tests first: `test_short_ids_mapped_back_to_uuids`, `test_unknown_short_ids_dropped`, `test_generation_distributes_types_and_groups`, `test_language_instruction_follows_sources`.
Verify: GATE and EVAL.

**P2-04: Schema gate.** `rag-engineer`. Depends on: P2-03.
Files: `qumind/pipelines/assessment/gates.py` (`Gate` Protocol, `SchemaGate`), `tests/fixtures/assessment/gates/`.
Tests first: `test_schema_gate_keeps_valid_fixture`, `test_schema_gate_drops_mc_with_two_correct`, `test_schema_gate_drops_uncited_question`, `test_schema_gate_drops_citation_outside_context`.
Verify: GATE.

**P2-05: Grounding gate.** `rag-engineer`. Depends on: P2-04.
Files: `gates.py` (`GroundingGate`), `prompts/verify_grounding.v1.md.j2`, fake `verifier` responder. The verifier sees only the cited chunks and the question, answers blind, and gives a support verdict. Code compares the blind answer with the key (MC and TF compared exactly; fill-in and short answer use the A11 normalization, then the verifier's verdict).
Tests first: `test_grounding_keeps_supported_question`, `test_grounding_drops_key_mismatch`, `test_grounding_drops_unsupported_verdict`, `test_verifier_never_sees_uncited_chunks`, `test_verifier_role_used_not_generator`.
Verify: GATE and EVAL.

**P2-06: Ambiguity gate.** `rag-engineer`. Depends on: P2-05.
Files: `gates.py` (`AmbiguityGate`, multiple choice only), `prompts/check_ambiguity.v1.md.j2`.
Tests first: `test_ambiguity_drops_mc_with_two_defensible_options`, `test_ambiguity_keeps_clear_mc`, `test_ambiguity_skips_non_mc`.
Verify: GATE and EVAL.

**P2-07: Dedup gate.** `rag-engineer`. Depends on: P2-04, P1-26.
Files: `gates.py` (`DedupGate`: embeds the question text with the `embedder` role, threshold from config, keeps the first occurrence, metered).
Tests first: `test_dedup_drops_near_duplicate`, `test_dedup_keeps_distinct_questions`, `test_dedup_across_regeneration_rounds`.
Verify: GATE.

**P2-08: Pipeline orchestration.** `rag-engineer`. Depends on: P2-05, P2-06, P2-07, P1-41.
Files: `qumind/pipelines/assessment/pipeline.py`, with the entry point in `pyproject.toml`. Steps: retrieve, generate, gates in order, regeneration (max 2 rounds, missing count only, existing stems passed in to avoid repeats), `shortfall`, failure below the configurable 50% threshold (`generation_shortfall`), and `prompt_version` set.
Tests first: `test_gates_run_in_spec_order`, `test_regenerates_only_missing_count_max_two_rounds`, `test_shortfall_reported_honestly`, `test_job_fails_below_half_survivors`, `test_no_gate_failed_item_ever_returned`, `test_transient_model_error_bubbles_for_job_retry`.
Verify: GATE+I and EVAL.

**P2-09: API, webhook, and CLI wiring.** `python-coder`. Depends on: P2-08, P1-42, P1-43.
Files: job union picks up `assessment` automatically through the registry; OpenAPI snapshot; webhook payload snapshot with assessment output; `qumind/cli/harness.py` gets an `assess` command.
Tests first: `test_post_assessment_job_end_to_end_with_webhook`, `test_cli_assess_prints_valid_output`, snapshots.
Verify: GATE+I and snapshot check.

**P2-10: Golden set (English and Indonesian).** `rag-engineer`. Depends on: P1-47. Blocked for final labels on O8.
Files: `evals/data/synthetic/{en,id}/assessment/`: synthetic collections; labelled seed questions with correct keys; **seeded bad-key and ambiguous fixtures** for gate precision and recall; a README with provenance. No real client data.
Tests first: `test_golden_set_schema_valid`, `test_every_language_has_bad_key_fixtures`.
Verify: GATE.

**P2-11: Assessment eval metrics.** `rag-engineer`. Depends on: P2-08, P2-10.
Files: `evals/suites/{smoke.py,full.py}` and `evals/metrics.py` additions. Measures grounding and ambiguity gate precision and recall on the seeded fixtures; answer-key correctness via (a) a human-audit sample export (CSV) and (b) a judge-model proxy; duplicate rate, coverage evenness, latency, tokens per job, and the shortfall rate. Each metric is reported per language.
Tests first: `test_gate_precision_recall_known_values`, `test_audit_export_contains_sources_and_key`.
Verify: EVAL, with baselines committed in `evals/baselines/smoke.json`.

**P2-12: Real-model eval runbook and run.** `devops-ci` (environment) and `rag-engineer` (run and report). Depends on: P2-11, O1, O9.
Files: `docs/runbooks/real-model-evals.md`, compose `gpu` profile settings, an optional `workflow_dispatch` job for a self-hosted GPU runner.
Verify: `uv run python -m evals.run --suite full --models local` with the numbers attached to the PR (Phase 2b).

**P2-13: Phase 2 exit verification.** `qa-gatekeeper`, then a `qumind-architect` final review and spec update. Depends on: all of the above.
Verify: GATE+I, combined coverage, EVAL, the checklist, and the spec §6.8 text matched to the implementation.

---

## 7. Milestones and checkpoints

| Milestone | Tasks | Checkpoint |
|---|---|---|
| M1.1 Foundation | P1-00 to P1-05 | GATE green on the scaffold; architecture tests live; compose up |
| M1.2 Control plane | P1-06 to P1-13 | RLS harness plus first isolation tests; authenticated namespace API; OpenAPI snapshot in place |
| M1.3 Gateway and metering | P1-14 to P1-19 | Fake server; structured output with repair; every call metered |
| M1.4 Ingestion | P1-20 to P1-30 | md, txt, and pdf indexed; idempotency proven; previous version served during re-index. **Needs O1 (dimension) and O3.** |
| M1.5 Topics | P1-31 to P1-34 | Canonical topics and aliases; topics API |
| M1.6 Retrieval | P1-35 to P1-37 | All three strategies with allow-list and coverage tests. **Phase 2 may start in parallel.** |
| M1.7 Jobs | P1-38 to P1-45 | Echo job end to end with a signed webhook; purge; rate limits |
| M1.8 Harness, evals, ops | P1-46 to P1-50 | **Phase 1 exit** (architect review) |
| M2.1 Generation | P2-01 to P2-03 | Raw questions from fakes, cited |
| M2.2 Gates | P2-04 to P2-07 | Keep and drop fixtures for every gate |
| M2.3 Pipeline | P2-08, P2-09 | Assessment job end to end via API and CLI (**Phase 2a**) |
| M2.4 Quality | P2-10 to P2-13 | Golden set; real-model numbers against O2 thresholds (**Phase 2b**) |

Rough size: Phase 1 is about 51 tasks, or 35 to 45 engineer-days. Phase 2 is about 13 tasks, or 10 to 14 engineer-days, plus real-model eval iterations, which depend on O1 and O2. These estimates are indicative only.

---

## 8. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Filtered HNSW returns fewer than k rows, or the planner skips the filters | Too little context, or a pressure to post-filter | B19 (pgvector ≥ 0.8 iterative scans), EXPLAIN and recall tests in P1-25 and P1-37 |
| RLS misconfiguration (owner role used at runtime, unset context) | Cross-namespace leak (security incident) | Non-owner app role, `FORCE RLS`, fail-closed `NULLIF` policy, `test_app_role_cannot_bypass_rls`, explicit `namespace_id` in every query |
| Model choice (O1) late or changes the dimension | Migration 0005 rework; Phase 2b blocked | Fixed 1024 recommendation; dimension check at startup; keep 0005 unmerged until O1 |
| Fake-model evals give false confidence | Bad keys reach clients | Phase 2b real-model sign-off is a hard gate; seeded bad-key fixtures; human audit sample (O8) |
| Verifier shares blind spots with the generator | Grounding gate misses bad keys | Different model family for `verifier` (spec §6.9); measure gate recall per language |
| Indonesian quality of local models | Fails the Indonesian parity threshold | Indonesian in every suite from Phase 1; evaluate candidates early (P2-12 can start once P2-08 lands) |
| pypdfium2 gives weak structure for PDFs | Poor chunks for PDF-heavy clients | Parser Protocol; Docling adapter later if evals show a gap |
| arq maintenance status | Library risk | `TaskQueue` Protocol; DB is the source of truth; swap candidates noted (B1) |
| SSRF through file fetch URLs or webhook URLs | Internal network exposure | D30 egress guard (P1-30c): resolve-then-connect with IP pinning, public unicast only, re-validated redirects, port allow-list, no proxies; P1-43 reuses it; HTTPS webhook URLs required in production; webhook URLs set by the operator via CLI only. Residual: `fetch_blocked` vs `fetch_failed` (`dns_failed`) lets an API-key holder learn whether an internal host name resolves (accepted; O20) |
| Topic-merge races and threshold sensitivity | Duplicate or over-merged topics | Advisory lock; merge-purity eval metric; threshold in config |
| Docker is required for integration tests on macOS | Developer friction | Document Docker Desktop or colima; unit tests stay Docker-free |
| No git remote yet (O9) | CI can't gate early tasks | Run GATE+I locally until the remote exists; `qa-gatekeeper` reports actual output |

---

## 9. Out of scope (Phases 1 and 2)

- `similarity` retrieval, hybrid full-text search, the `reranker` role implementation, and the `doc_qa`, `summarize`, and `extract` pipelines (spec §8.3). The `reranker` role exists in the config enum only.
- Essay or open-ended questions and AI grading; storing end-user data; billing or invoicing; an admin UI; self-serve signup (spec §2 non-goals).
- Image or OCR extraction from PDFs; Docling; S3-compatible storage; background re-embedding for a model change. The design allows for each, but none is built.
- Indexing webhooks (clients poll `GET .../status`). Data-retention TTL jobs (none in Phase 1 per O5/D11).
- Any client integration or client-specific mapping (client repos only).
- Production deployment topology and scaling (spec §10, later).

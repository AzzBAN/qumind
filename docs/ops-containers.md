# Containers, compose and CI

One image (`Dockerfile`, multi-stage, digest-pinned bases, non-root uid 10001, `uv sync --frozen --no-dev`) with
three uses chosen by `command`: `qumind-api` (default), `qumind-worker`, and `alembic upgrade head` (the `migrate` job).
No configuration or secret is baked in; everything is `QUMIND_*` environment (see `.env.example`).

## Local stack

```bash
cp .env.example .env            # set QUMIND_API_KEY_PEPPER and QUMIND_SECRET_ENCRYPTION_KEY
docker compose up -d --build    # postgres, redis, migrate (one-shot), api, worker
curl -fsS localhost:8000/healthz && curl -fsS localhost:8000/readyz
docker compose --profile admin run --rm admin client-app --help   # operator CLI
docker compose --profile dev-models up -d    # + ollama
docker compose --profile gpu up -d           # + vllm (needs QUMIND_VLLM_MODEL)
```

Postgres bootstraps three roles from `deploy/sql/bootstrap_roles.sql` on first init: `qumind_owner`
(migrations, purge, admin CLI), `qumind_app` (runtime, RLS applies) and `qumind_sweeper` (NOLOGIN).

### Roles

| Role | Purpose |
|---|---|
| `qumind_owner` | Owns the schema and database. Used only for migrations, purge and admin CLI writes. LOGIN, not superuser, not BYPASSRLS. |
| `qumind_app` | Runtime role for api and worker. LOGIN, non-owner, NOBYPASSRLS, so RLS applies. Gets only the table privileges each migration grants explicitly. |
| `qumind_sweeper` | NOLOGIN owner of the `SECURITY DEFINER` sweeper functions (spec D31, B16). Not the table owner, not BYPASSRLS. `qumind_owner` can `SET ROLE` to it but does not inherit its privileges. |

### Existing developer databases: re-run the bootstrap before migration 0008

The bootstrap runs only when the postgres data volume is empty (`docker-entrypoint-initdb.d`). A database
created before `qumind_sweeper` existed will not have the role, and migration
`20261117_0008_create_jobs` fails fast with:

```
role qumind_sweeper is missing: run deploy/sql/bootstrap_roles.sql (spec D31)
```

The script is idempotent. Re-run it against the running compose database as the bootstrap superuser. The
container already has `QUMIND_DB_OWNER_PASSWORD` and `QUMIND_DB_APP_PASSWORD` in its environment, and the
script reads them with `\getenv`:

```bash
docker compose exec -T postgres sh -c \
  'psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB" -f /docker-entrypoint-initdb.d/bootstrap_roles.sql'
docker compose run --rm migrate        # then apply migrations
```

Re-running re-asserts role attributes and passwords, so the passwords must match your `.env` (or the dev
defaults). If you would rather start clean, `docker compose down -v` drops the volume and the next `up`
bootstraps from scratch (this deletes all local data).

## Receiving webhooks locally

Webhook delivery is HTTPS and public addresses only, in every environment (D30 egress policy). The guard
has no plain-HTTP or private-target mode, so `http://localhost:...` and private/loopback callback URLs are
rejected. There is no dev override: `QUMIND_WEBHOOK__ALLOWED_PORTS` (default `443`) is the only knob, and it
widens ports, not schemes or addresses. To receive webhooks on a dev machine, expose your receiver through
an HTTPS tunnel with a public hostname (for example cloudflared or ngrok) and register that URL.

## Credential scoping

`QUMIND_ADMIN_DATABASE_URL` (owner) goes only to `migrate`, `worker` and `admin`. The `api` service gets
`QUMIND_DATABASE_URL` (app role) only. CI asserts this on the rendered compose config.

## Required model config (D40)

Both `api` and `worker` enforce model-role configuration at startup and refuse to start if any
required role is missing:

- **`embedder`** (`QUMIND_MODELS__EMBEDDER__BASE_URL`, `QUMIND_MODELS__EMBEDDER__MODEL`): required
  by both `api` and `worker` (the API reads the embedding model name at startup; the worker also
  probes embedding dimensions against Postgres).
- **Pipeline-declared `required_roles` (D40):** at startup, both `api` and `worker` check every
  installed pipeline's `required_roles` against configured `QUMIND_MODELS__*` roles (config-only
  check on `api` — no live model-server probe at API boot) and refuse to start, naming the pipeline
  and the missing role, when any is unconfigured. With the two built-in pipelines installed:
  - `grounded_generation` requires `generator` and `verifier`.
  - `grounding_check` requires `verifier`.

A standard deployment with the built-in pipelines therefore configures at least `embedder`,
`generator`, and `verifier` (plus `topic_extractor` for document indexing).

## Pipeline limits and context-window sizing

All sync-route and pipeline limits live in environment variables (see `.env.example` for every
variable and default) so the OpenAPI schema stays deployment-independent. Over-limit requests fail
with `422` (`validation_error` on sync routes, `invalid_job_input` on jobs); nothing is truncated.

### Sync routes (`QUMIND_RETRIEVAL__*`, `QUMIND_SIMILARITY__*`)

- **Retrieval (`QUMIND_RETRIEVAL__*`):** `MAX_COLLECTION_KEYS` (default `20`), `MAX_TOKENS`
  (default `32000`).
- **Similarity (`QUMIND_SIMILARITY__*`):** `MAX_TEXTS` (`200`), `MAX_TEXT_CHARS` (`2000`),
  `MAX_TOTAL_CHARS` (`100000`) — each applied independently to `texts` and `against` — and
  `MAX_PAIRS` (`1000`). Embedding batch sizing is controlled by
  `QUMIND_MODELS__EMBEDDER__BATCH_SIZE`. If a deployment lowers `QUMIND_SIMILARITY__MAX_PAIRS`
  below `200` (the request default), clients must pass an explicit `max_pairs` within the limit.

### `grounded_generation` (`QUMIND_GROUNDED_GENERATION_*`)

- **Request & budget limits:** `MAX_TASKS` (`25`), `MAX_CHUNKS_PER_TASK` (`40`),
  `MAX_COUNT_PER_TASK` (`20`), `MAX_TOTAL_COUNT` (`100`), `MAX_COLLECTION_KEYS` (`20`),
  `MAX_INSTRUCTION_CHARS` (`4000`, shared with the client schema's `title`/`description` text),
  `MAX_CONTEXT_TOKENS` (`16000`), `CONTEXT_SAFETY_MARGIN_PERCENT` (`10`, keeping `14400` stored
  source tokens per task by default).
- **Run-time & concurrency settings:** `MAX_OUTPUT_TOKENS_PER_RESULT` (`400`),
  `TASK_CONCURRENCY` (`2`), `VERIFICATION_CONCURRENCY` (`4`), `VERIFIER_MAX_OUTPUT_TOKENS` (`512`).
- **Client JSON Schema limits (D35 defaults):** `MAX_SCHEMA_BYTES` (`16384`), `MAX_SCHEMA_DEPTH`
  (`5`), `MAX_SCHEMA_NODES` (`200`), `MAX_SCHEMA_ENUM_VALUES` (`50`), `MAX_SCHEMA_STRING_LENGTH`
  (`4000`), `MAX_SCHEMA_ARRAY_ITEMS` (`50`), `MAX_SCHEMA_DESCRIPTION_CHARS` (`300`),
  `MAX_SCHEMA_TITLE_CHARS` (`80`). **A deployment that changes any `MAX_SCHEMA_*` value must
  document its custom limits to its clients.**
- **Context-window sizing:**
  - **Generator:** `max_context_tokens` + Qumind's prompt + **the client schema counted twice**
    (once serialized in the user prompt text and once in `response_format`) +
    `max_output_tokens_per_result × max_count_per_task` + `REPLY_ENVELOPE_TOKENS` (`64`) must fit
    the generator model's context window (defaults are sized for a 32k-token model).
  - **Verifier (inline verification):** each item's cited chunks (at most one task's chunks) +
    Qumind's verifier prompt + `verifier_max_output_tokens` must fit the verifier model's context
    window.
  - **Verifier fan-out:** per-job inline verification can issue up to
    `task_concurrency × verification_concurrency` concurrent calls (default `2 × 4 = 8` per job),
    bounded per worker process by `QUMIND_MODELS__VERIFIER__MAX_CONCURRENCY`.

### `grounding_check` (`QUMIND_GROUNDING_CHECK_*`)

- **Limits & concurrency:** `MAX_ITEMS` (`50`), `MAX_CLAIM_CHARS` (`2000`),
  `MAX_CHUNKS_PER_ITEM` (`20`), `MAX_COLLECTION_KEYS` (`20`), `MAX_SOURCE_TOKENS_PER_ITEM`
  (`16000`), `MAX_OUTPUT_TOKENS` (`512`), `ITEM_CONCURRENCY` (`4`, bounded by the `verifier` role
  concurrency cap).
- **Context-window sizing (verifier):** `max_source_tokens_per_item` (applied directly with **no
  safety margin**, D39) + Qumind's verifier prompt + `max_output_tokens` must fit the verifier
  model's context window.

## Upgrading the base images

Bases are pinned by digest in `Dockerfile` (`PYTHON_IMAGE`, `UV_IMAGE`); Dependabot proposes bumps.
To refresh by hand: `docker pull <tag>` and copy the digest from `docker images --digests`.

## CI jobs (`.github/workflows/ci.yaml`)

`lint-types` (uv lock --check, ruff, mypy, OpenAPI and webhook snapshot `--check`), `tests` (unit then
integration via testcontainers, combined coverage >= 80%), `migrations` (up/down/up on a pgvector service with the
bootstrap roles), `evals` (smoke suite against the fakes), `image` (docker build, non-root, compose config, owner-URL check),
and `evals-real-models` (optional `workflow_dispatch` job on `[self-hosted, gpu]`, gated by `run_real_model_evals: true`; see
[real-model-evals.md](runbooks/real-model-evals.md)).

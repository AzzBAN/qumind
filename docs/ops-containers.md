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

## Required model config

The `embedder` role (`QUMIND_MODELS__EMBEDDER__BASE_URL` and `QUMIND_MODELS__EMBEDDER__MODEL`) must be
configured for both `api` and `worker`. The API reads the embedding model name at startup, so it refuses
to start without it, not only the worker.

## Upgrading the base images

Bases are pinned by digest in `Dockerfile` (`PYTHON_IMAGE`, `UV_IMAGE`); Dependabot proposes bumps.
To refresh by hand: `docker pull <tag>` and copy the digest from `docker images --digests`.

## CI jobs (`.github/workflows/ci.yaml`)

`lint-types` (uv lock --check, ruff, mypy, OpenAPI and webhook snapshot `--check`), `tests` (unit then
integration via testcontainers, combined coverage >= 80%), `migrations` (up/down/up on a pgvector service with the
bootstrap roles), `evals` (smoke suite against the fakes), `image` (docker build, non-root, compose config, owner-URL check).

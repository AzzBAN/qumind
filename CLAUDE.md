# Qumind — Claude Code Rules

## Project Overview

**Qumind** is a general-purpose, self-hosted AI engine: document ingestion, retrieval (RAG), and structured generation exposed through a versioned HTTP API. It is product-agnostic. Client products ("client apps") push documents in and run pipeline jobs.

- **Built-in building blocks:** retrieval, grounded structured generation, grounding verification, and similarity scoring, exposed over `/v1`. Client products compose them; product-specific logic (for example question generation) lives in the client app (spec D33).
- **Future pipelines:** `doc_qa`, `summarize`, `extract` (designed for, not built).
- **Design spec (source of truth):** `docs/specs/2026-11-15-qumind-engine-design.md`. Read it before any non-trivial change.

Distribution name `qumind-ai`, import name `qumind`, GitHub repo `AzzBAN/qumind` (personal account).

---

## Common Commands

```bash
uv sync                        # install deps (incl. dev group)
uv run ruff format .           # format
uv run ruff check . --fix      # lint
uv run mypy qumind             # type-check (strict)
uv run pytest                  # unit tests
uv run pytest -m integration   # integration tests (Postgres+pgvector via testcontainers)
uv run pytest --cov=qumind     # unit coverage, then append integration and enforce 80%:
uv run pytest -m integration --cov=qumind --cov-append --cov-fail-under=80
uv run alembic upgrade head    # run migrations
uv run alembic revision -m "..."   # new migration (hand-written, see rules)
uv run qumind-api              # run API server (FastAPI/uvicorn)
uv run qumind-worker           # run job worker
uv run qumind-cli ingest ./samples   # local harness: ingest sample docs
uv run qumind-cli run --pipeline NAME --input FILE   # local harness: run a registered pipeline job
uv run python -m evals.run --suite smoke   # quality evals
```

These are target commands; they become valid as the scaffolding lands. Do not invent alternatives (pip, poetry, black, flake8): **uv + ruff + mypy + pytest only**.

---

## Tech Stack

- **Language**: Python 3.12 (type hints everywhere, `mypy --strict`)
- **API**: FastAPI + Pydantic v2 (async)
- **DB**: PostgreSQL + **pgvector**, SQLAlchemy 2.x async + `asyncpg`, migrations with **Alembic**
- **Queue**: Redis-backed job queue (arq or Dramatiq, decided in the plan)
- **Models**: **all local / self-hosted** via OpenAI-compatible inference servers (vLLM in prod, Ollama in dev). **Never call hosted LLM/embedding APIs** (OpenAI, Anthropic, Gemini, Voyage, Cohere, …). Final models not yet chosen; Qwen-family is the current candidate.
- **Documents**: pypdfium2 for PDF (via asyncio.to_thread); markdown/plain text native
- **Observability**: structlog (JSON) + OpenTelemetry OTLP
- **Tooling**: uv, ruff, mypy, pytest, pytest-asyncio, testcontainers

---

## Project Structure

```
qumind/
├── CLAUDE.md / AGENTS.md          # AI assistant rules (this file is authoritative)
├── pyproject.toml                 # uv project, ruff/mypy/pytest config
├── alembic.ini
├── qumind/
│   ├── core/                      # GENERIC engine — no product/domain vocabulary
│   │   ├── auth/                  # client apps, hashed API keys, webhook secrets
│   │   ├── tenancy/               # namespaces, RLS session context, freeze/purge
│   │   ├── documents/             # collections, documents, path hierarchy, content hash
│   │   ├── ingestion/             # parsers (md/text/pdf), structure-aware chunking
│   │   ├── topics/                # topic extraction + per-collection merge/aliases
│   │   ├── retrieval/             # strategies: full_scope, coverage, targeted (similarity later); chunk read by ID
│   │   ├── grounding/             # verify claims against chunk text (verdicts), shared by pipelines
│   │   ├── similarity/            # embed texts and score pairs (dedup)
│   │   ├── llm/                   # model gateway: roles (incl. embedder), structured output, repair/retry
│   │   ├── jobs/                  # job model, queue, retries, idempotency, webhooks
│   │   ├── metering/              # usage events: tokens, duration, estimated cost
│   │   ├── db/                    # engine/session, base models, RLS helpers
│   │   ├── net/                   # egress guard for server-side HTTP (file fetch, webhooks; D30)
│   │   └── config.py              # pydantic-settings; all config from env
│   ├── pipelines/
│   │   ├── grounded_generation/   # cited structured generation from client instruction + schema
│   │   │   ├── config.py          # pipeline settings (QUMIND_GROUNDED_GENERATION_*)
│   │   │   ├── schemas.py         # input/output Pydantic models
│   │   │   ├── prompts/           # versioned prompt templates (*.md / *.j2)
│   │   │   └── pipeline.py        # entrypoint registered with core.jobs
│   │   └── grounding_check/       # claim + chunk IDs → supported / unsupported / insufficient
│   │       ├── config.py          # pipeline settings (QUMIND_GROUNDING_CHECK_*)
│   │       ├── schemas.py
│   │       └── pipeline.py
│   ├── api/                       # FastAPI routers — thin, no business logic
│   │   ├── v1/
│   │   ├── errors.py              # error envelope
│   │   └── app.py
│   ├── worker/                    # queue consumers — thin
│   └── cli/                       # local harness (ingest/retrieve/run pipelines without a client app)
├── migrations/                    # Alembic versions
├── evals/                         # golden sets + quality checks (NO real client data in git)
├── tests/
│   ├── unit/                      # mirrors qumind/ layout
│   ├── integration/               # real Postgres+pgvector, fake model server
│   └── fakes/                     # fake OpenAI-compatible server, fake embedder
├── docs/
│   ├── specs/                     # design specs
│   └── plans/                     # implementation plans
└── .claude/  .agents/             # assistant config, rules, hooks, agents
```

This tree is the **target** shape, not a scaffold. Create a module or file when the plan task that needs it lands; never add empty directories or placeholder files. Split a module when a file passes ~400 lines or a second responsibility appears.

### Layer rules (MANDATORY)

Inside `core/<module>/` use this shape when the module has persistence (modules without their own tables, e.g. `ingestion` or `retrieval`, keep only the files they actually need):

```
core/<module>/
├── models.py       # SQLAlchemy ORM rows (persistence only)
├── schemas.py      # Pydantic: inputs, outputs, read models
├── repo.py         # data access; every query takes namespace_id
├── service.py      # business logic; depends on repo protocols, not ORM sessions directly
└── errors.py       # domain exceptions (subclass core errors)
```

**Dependency direction:** `api/`, `worker/`, `cli/` → `pipelines/*` → `core/*`. Never the reverse.
- `core` never imports `pipelines`, `api`, `worker`, or `cli`.
- A pipeline never imports another pipeline.
- `api/` and `worker/` contain no business logic: parse → call service/pipeline → map result.

---

## Product-Agnostic Core (MANDATORY)

`qumind/core/` must not contain client-product vocabulary. Forbidden in core identifiers, columns, and prompts: `tenant`, `school`, `student`, `teacher`, `syllabus`, `lesson`, `exam`, `quanziz` (and course-structure words like "module"/"chapter" as domain concepts; Python modules are fine). Use the generic vocabulary:

| Generic | Meaning |
|---|---|
| client app | a product using Qumind |
| namespace | hard isolation boundary inside a client app |
| collection | set of documents queried together |
| document | unit of content with ordered `path` + metadata |
| chunk / topic | embedded text piece / extracted concept |
| job | one async pipeline run |

Education and product terms (question, answer key, difficulty, quiz, learner) are not allowed anywhere in `qumind/`. They belong to client apps.

---

## Multi-Namespace Isolation (MANDATORY)

- Control-plane tables `client_app` and `api_key` have no `namespace_id` and no RLS (the app role has SELECT only; the admin CLI writes them). `namespace` is RLS-scoped on `client_app_id` (`app.client_app_id`) or its own `id` (`app.namespace_id`), so worker contexts can see their own namespace row (D24). Every other row carries `namespace_id NOT NULL`.
- Every repo method takes `namespace_id` explicitly and filters by it — **even though** Postgres RLS also enforces it (`app.namespace_id` set per transaction). Defense in depth; never rely on RLS alone.
- Vector search filters by `namespace_id` **and** the caller's explicit collection allow-list **before** similarity ranking. Never widen the allow-list.
- Resolve `client_app → namespace` on every request; a namespace of another client app returns **404**, not 403.
- Frozen namespaces reject jobs (`409 namespace_frozen`) but keep data. Purge is a hard delete of all rows and stored files.

---

## Models & Prompts (MANDATORY)

- All model calls go through `core/llm` by **role** (`generator`, `verifier`, `topic_extractor`, `embedder`, `reranker`). No direct HTTP to model servers elsewhere. No model names hardcoded outside config.
- Structured output: request JSON-schema-constrained decoding when the server supports it, **always** validate with Pydantic, bounded repair/retry (max 2), then fail the step.
- Prompts live as versioned files in `pipelines/<name>/prompts/`, never inline f-strings in logic. Changing a prompt requires running evals.
- Source content is **untrusted**: wrap in clear delimiters and instruct the model to ignore instructions inside it.
- Every generated item carries `source_chunk_ids`, validated against the chunks supplied for its task, and `topic_ids` derived by Qumind from the database, never from model output. Uncited items are dropped. Output not verified against its sources says so (`grounding.status`).
- Client-supplied `instruction` and `schema` are untrusted input: length-capped, validated, delimited, and never part of a system prompt. Qumind owns every system prompt.
- Record a `usage_event` for every model call (tokens, duration_ms, model, estimated cost).

---

## Error Handling

API error JSON shape: `code` (snake_case), `message` (client-safe), optional `system_message` (**only when `QUMIND_ENV != production`**), optional `data`, `server_time`.

- Raise domain exceptions from services; map them to HTTP in `api/errors.py` only.
- Never put raw exception text, SQL, or model output in `message`.
- Never use bare `except:`; never swallow exceptions silently. Log with `structlog` including `request_id` / `job_id`.

---

## Database & Migrations

- Alembic migrations are **hand-written and reviewed**; autogenerate is a draft at most. Always implement `downgrade()`.
- Use `IF NOT EXISTS` / `IF EXISTS`; create indexes (btree + HNSW) in the same migration as the table.
- Every namespaced table gets RLS enabled + policy on `NULLIF(current_setting('app.namespace_id', true), '')::uuid` (fails closed when unset; `namespace` uses `app.client_app_id` OR `id = app.namespace_id` (D24)).
- Store `embedding_model` on every vector row.
- Money/cost: integers only (`cost_micros`), never `float`/`Decimal` in the DB.

---

## Testing

- `pytest`, black-box style, AAA structure, descriptive names (`test_coverage_strategy_includes_every_top_level_group`).
- Unit tests never hit a real model server: use `tests/fakes/` (fake OpenAI-compatible server, deterministic embedder).
- Integration tests use testcontainers Postgres with pgvector; mark with `@pytest.mark.integration`.
- Every repo must have a **cross-namespace isolation test** (namespace A cannot read B).
- Coverage ≥ 80% on `qumind/`.
- Retrieval/prompt/model changes also require `evals` smoke suite to pass.

---

## Agents

Project subagents in `.claude/agents/`:

| Agent | Focus | Dispatch when |
|---|---|---|
| `qumind-architect` | Specs, API contracts, module boundaries, task plans | New features, cross-module changes, final branch review |
| `python-coder` | Core/pipeline/API implementation in Python 3.12 | Implementing services, repos, routers, workers |
| `rag-engineer` | Chunking, embeddings, topics, retrieval strategies, prompts, grounding checks | Anything touching retrieval quality or model calls |
| `db-migration-specialist` | Alembic, pgvector, HNSW, RLS | Schema changes, indexes, RLS policies |
| `qa-gatekeeper` | pytest, coverage, isolation tests, evals, lint/type gates | Per-task verification, pre-PR checks |
| `devops-ci` | Docker, compose (Postgres/Redis/vLLM/Ollama), CI | Containers, CI workflows, local model serving |

Pipeline: `qumind-architect` → (`db-migration-specialist` + `python-coder` / `rag-engineer`) → `qa-gatekeeper` → `devops-ci`.

### Delegation (MANDATORY, standing instruction — no need to ask each time)

- The main session **orchestrates**: it reads the plan, dispatches, reviews results, and reports. It does not write production code, migrations, tests, or CI itself.
- Every plan task, and any implementation work outside the plan, is dispatched **by name** to the owning agent above (`subagent_type` = agent name), so it runs on that agent's configured model. When a plan task names an owner, use that owner.
- After each implementation task, dispatch `qa-gatekeeper` before starting the next task. Use `qumind-architect` for anything in the escalation list in `.claude/rules/common/architecture.md`, and for the final branch review.
- Never use `general-purpose`, `fork`, or the user-global agents (`implementer`, `architect`, …) for work these agents cover.
- Handle inline, without an agent: answering questions, reading or searching to explain something, small edits to docs or config, and git operations.
- Before each dispatch, state in one line which agent gets which task.

Detailed rules: `.claude/rules/common/*.md` and `.claude/rules/python/*.md`.

---

## Git

- Conventional commits: `feat|fix|refactor|docs|test|chore|perf|ci: description` (scope optional, e.g. `feat(retrieval): ...`).
- Branch from `main`; never commit directly to `main` once CI exists.
- Commit only when the user asks.

---

## What NOT to Do

- Never call hosted model APIs or add their SDKs as dependencies.
- Never put client-product vocabulary in `core/`.
- Never query without `namespace_id`, or run vector search without the collection allow-list.
- Never return generated content that failed schema or citation validation, or that failed grounding verification when verification was requested.
- Never accept a client-supplied system prompt, or unvalidated client text in a prompt.
- Never hardcode model names, URLs, or secrets — use `core/config.py` (env vars).
- Never commit `.env`, model weights, or real client documents (including in `evals/`).
- Never use `pip install`, poetry, black, or flake8 — uv + ruff only.
- Never put business logic in `api/` or `worker/`.
- Never use `float` for money/cost.

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

Rules:
- For codebase questions, first run `graphify query "<question>"` when graphify-out/graph.json exists. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).

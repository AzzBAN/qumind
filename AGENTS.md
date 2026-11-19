# AGENTS.md — Qumind

Entry point for AI coding assistants (Codex, Cursor, Antigravity, Devin, OpenCode, etc.).

**The authoritative rules live in [`CLAUDE.md`](CLAUDE.md). Read it first. If anything here conflicts with `CLAUDE.md`, `CLAUDE.md` wins.**

Design spec: [`docs/specs/2026-11-15-qumind-engine-design.md`](docs/specs/2026-11-15-qumind-engine-design.md).
Detailed rules: [`.claude/rules/common/`](.claude/rules/common/) and [`.claude/rules/python/`](.claude/rules/python/).

## What this repo is

A general-purpose, self-hosted AI engine (ingestion → RAG retrieval → structured generation) behind a versioned HTTP API. Client products push documents and use its building blocks and pipelines (built-in: retrieval, grounded generation, grounding verification, similarity).

## Non-negotiables (summary)

1. **Python 3.12, uv, ruff, mypy --strict, pytest.** No pip/poetry/black/flake8.
2. **Local models only**, through `qumind/core/llm` by role. No hosted LLM/embedding APIs or SDKs.
3. **`core/` is product-agnostic.** No `tenant/student/lesson/exam/quanziz` vocabulary there; no education or product terms anywhere in `qumind/`.
4. **Dependency direction:** `api|worker|cli → pipelines → core`. Pipelines never import each other.
5. **Namespace isolation:** every query takes and filters `namespace_id`; vector search also filters the collection allow-list before ranking. RLS is a second layer, not the only one.
6. **Generated output must pass schema and citation validation, and grounding verification when requested,** and carries `source_chunk_ids` and derived `topic_ids`.
7. **Prompts are versioned files**; prompt/model/retrieval changes require the eval smoke suite.
8. **Errors:** `{code, message, system_message?, data?, server_time}`; `message` is always client-safe.
9. **Migrations:** hand-written Alembic with `downgrade()`, RLS policy on every namespaced table.
10. **Never commit** secrets, `.env`, model weights, or real client documents.

## Verify before claiming done

```bash
uv run ruff format --check . && uv run ruff check . && uv run mypy qumind && uv run pytest
```

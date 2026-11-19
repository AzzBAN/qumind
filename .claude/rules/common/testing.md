# Testing Rules

## Minimum coverage: 80% on `qumind/`

## Layers

| Layer | Tooling | Rules |
|---|---|---|
| Unit | pytest, pytest-asyncio | No network, no DB, no model server. Use `tests/fakes/`. |
| Integration | testcontainers (Postgres + pgvector, Redis) | Mark `@pytest.mark.integration`. Real migrations applied. |
| Contract | OpenAPI snapshot diff, webhook schema tests | Fail on unintended changes. |
| Evals | `evals/` runner | Quality, not correctness. Smoke suite in CI; full suite on demand. |

## TDD

Write the failing test first, make it pass, then refactor. Bug fixes start with a test that reproduces the bug.

## Fakes, not mocks, for models

- `tests/fakes/model_server.py`: an OpenAI-compatible fake returning scripted JSON per role.
- `tests/fakes/embedder.py`: a deterministic embedder (hash → vector), so similarity tests are stable.
- Prefer fakes at the HTTP boundary over `unittest.mock` patching internals.

## Required tests

- Cross-namespace isolation per repo (read, update, delete).
- Idempotency: same `content_hash` on an indexed document → no re-embed; a `failed` document is re-queued (`reindex_queued`); same `idempotency_key` → same job.
- Retrieval: `coverage` includes every top-level group; `targeted` returns only chunks linked or near the given topics; all strategies respect the allow-list.
- Checks: schema, citation, and grounding verification each drop a known-bad fixture and keep a known-good one; a chunk ID from another namespace, outside the allow-list, or stale is rejected identically to a missing one.
- Purge deletes rows and files.
- Migrations: upgrade → downgrade → upgrade on an empty DB.

## Style

- AAA (Arrange, Act, Assert), one behavior per test, descriptive names: `test_frozen_namespace_rejects_new_jobs`.
- Table-driven with `pytest.mark.parametrize`.
- No sleeps; use fake clocks (`time-machine`) for time-based logic.

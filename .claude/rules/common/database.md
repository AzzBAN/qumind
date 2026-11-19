# Database Rules (PostgreSQL + pgvector)

## Migrations (Alembic)

- Hand-written and reviewed. Autogenerate may be used as a draft only.
- Every migration implements `downgrade()`, and both directions are tested in CI on an empty DB.
- Use `IF NOT EXISTS` / `IF EXISTS`. Create indexes in the same migration as their table.
- Never edit a migration that has been merged; add a new one.
- Name revisions descriptively: `20261115_0001_create_namespace.py`.

## Tables

- UUID primary keys, `created_at` / `updated_at` `timestamptz NOT NULL DEFAULT now()`.
- Soft delete (`deleted_at`) only where the spec says so; namespace purge is a hard delete.
- `usage_event.source` is `job`, `indexing`, or `request`; `request` rows carry a `request_id` and no job or document (D36).
- Every namespaced table: `namespace_id uuid NOT NULL` + FK + index, `ENABLE ROW LEVEL SECURITY`, `FORCE ROW LEVEL SECURITY`, and a policy using `NULLIF(current_setting('app.namespace_id', true), '')::uuid` (fails closed when unset).
- Control-plane tables `client_app` and `api_key` have no `namespace_id` and no RLS (app role SELECT only; the admin CLI writes them). `namespace` has RLS on `app.client_app_id` OR `id = app.namespace_id` (D24).
- The app connects as a non-owner role so RLS applies. A separate privileged role is used only for migrations and purge jobs.

## Vectors

- `vector(N)` dimension comes from the embedding model; changing models means a new column or a re-embed migration, never mixed dimensions.
- HNSW index with `vector_cosine_ops`; tune `m`, `ef_construction`, and runtime `hnsw.ef_search` via evals.
- Store `embedding_model` on every vector row and filter by it in queries.
- Queries put namespace + collection filters in the same statement as `ORDER BY embedding <=> :q LIMIT k`; check with `EXPLAIN` that filters are applied.

## Money / cost

Integers only (`bigint cost_micros`) plus `currency`. Never `float`, `real`, or `numeric` for cost.

## Access patterns

- Repos use SQLAlchemy 2.x async with explicit `select()`; no lazy loading in async code (`lazy="raise"`).
- Every repo call receives the session from the service or unit of work; repos never open their own transactions.
- Bulk inserts (chunks, embeddings) use batched `insert().values([...])`, never row-by-row loops.

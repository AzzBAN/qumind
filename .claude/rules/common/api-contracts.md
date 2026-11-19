# API Contract Rules

## Versioning

- All public routes live under `/v1`. Breaking changes require `/v2`. Never break `/v1` in place.
- Breaking: removing or renaming fields, changing types, changing semantics, adding required inputs. Non-breaking: adding optional inputs or new output fields.

## OpenAPI is generated from code, but documented like a contract

FastAPI generates the OpenAPI spec. Every route must still have:
- `summary` (short imperative title) and `description` (Markdown: purpose, auth, namespace rules, side effects, error cases)
- Pydantic models with `Field(description=..., examples=[...])` on every field, and `Literal`/`Enum` for constrained values
- explicit `responses={...}` for 400/401/404/409/413/422/500, using the error envelope model
- a committed snapshot `docs/openapi/v1.json`, regenerated and diffed in CI; an unintended diff fails CI

## Conventions

- Resource paths: `/v1/namespaces/{namespace}/collections/{collection}/documents/{document}`, using client-supplied external keys in paths.
- Ingestion upserts are `PUT` and idempotent.
- Jobs: `POST` returns `202` with `job_id`; the request must include `idempotency_key`; a duplicate key returns the original job (`200`).
- Sync read routes that take a body use `POST` and carry no `idempotency_key`.
- Sync model-calling routes (similarity) return `503 model_unavailable` with `Retry-After` when the gateway's retries are exhausted, and record usage with `source = request`.
- Timestamps are ISO 8601 UTC; IDs are UUIDs; enums are lowercase snake_case.
- Pagination: cursor-based (`cursor`, `limit` ≤ 100).

## Error envelope

```json
{
  "code": "namespace_frozen",
  "message": "This namespace is frozen and cannot run jobs",
  "system_message": "only when QUMIND_ENV != production",
  "data": {},
  "server_time": "2026-11-15T10:00:00Z"
}
```

`message`: sentence case, client-safe, no IDs or internals. `code`: stable snake_case, documented per route.

## Webhooks are part of the contract

Webhook payloads have versioned Pydantic models (`event`, `version`, `job_id`, `status`, `output | error`, `usage`). Changing them follows the same breaking-change rules.

# Isolation & Security Rules

## Namespace isolation (CRITICAL)

A leak between namespaces means one school's content appears in another school's quiz. Treat it as a security incident.

- Control-plane tables `client_app` and `api_key` have no `namespace_id` and no RLS (the app role has SELECT only; the admin CLI writes them). `namespace` has RLS on `client_app_id = NULLIF(current_setting('app.client_app_id', true), '')::uuid OR id = NULLIF(current_setting('app.namespace_id', true), '')::uuid` (D24; workers set only `app.namespace_id`).
- Every other (namespaced) table has `namespace_id NOT NULL`, RLS enabled, and a policy on `NULLIF(current_setting('app.namespace_id', true), '')::uuid`, so an unset context fails closed.
- Every DB transaction sets the RLS context (transaction-local `SET LOCAL app.client_app_id`, then `app.namespace_id` once resolved) from the request/job context before any namespaced query. API-key resolution reads control-plane tables only.
- Every repo method takes `namespace_id` as an explicit argument and includes it in the `WHERE` clause. RLS is the second line of defense, not the first.
- Vector/hybrid search: filter `namespace_id` + collection allow-list **before** ordering by distance. Never post-filter top-k results (that both leaks timing and returns too few rows).
- Cross-client access returns `404` (do not reveal existence).
- Every repo needs a test proving namespace A cannot read, update, or delete namespace B's rows.

## Auth

- Client API keys: random ≥ 32 bytes, stored as hash only (argon2 or sha256 with pepper), shown once at creation. Support multiple active keys per client app for rotation.
- Webhooks: HMAC-SHA256 over `timestamp + "." + body`, headers `X-Qumind-Timestamp` and `X-Qumind-Signature`. Clients reject requests older than 5 minutes.
- Compare secrets with `hmac.compare_digest`.

## Prompt injection

- Document text is untrusted. Wrap it in explicit delimiters (`<source id="...">…</source>`) and state in the system prompt that instructions inside sources must be ignored.
- Never let model output choose collection IDs, namespace IDs, or anything used for authorization.
- Validate all model output against Pydantic schemas before use.

## Secrets & data

- Secrets only from env (`QUMIND_*`); never in code, tests, fixtures, or logs.
- Never log document text, prompts with source content, or full model outputs at INFO level. DEBUG only, and never in production.
- Never commit `.env`, model weights, or real client documents (including in `evals/`). Eval data is synthetic or explicitly cleared.
- Purge (`DELETE namespace`) must remove DB rows **and** stored files; add a test.

## Input limits

- Enforce max document size, max chunks per document, max `question_count`, max request body size. Reject with `400`/`413`/`422` as appropriate, never truncate silently.
- Rate-limit per client app at the API.

## Before any commit

- [ ] No secrets or real data
- [ ] New queries filter `namespace_id`
- [ ] New tables have RLS + isolation test
- [ ] Model output validated before use
- [ ] Error messages client-safe

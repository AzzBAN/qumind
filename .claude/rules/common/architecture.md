# Architecture Rules

## Modular monolith: core + pipelines

Qumind is one deployable with strict internal boundaries:

```
api/  worker/  cli/        thin adapters (HTTP, queue, local harness)
        │
        ▼
pipelines/<name>/          use cases (grounded_generation, grounding_check; later doc_qa, summarize, extract)
        │
        ▼
core/<module>/             generic engine capabilities
```

- `core` never imports from `pipelines`, `api`, `worker`, or `cli`.
- Pipelines import only `core`. A pipeline never imports another pipeline. Shared logic moves down into `core`.
- Adapters (`api`, `worker`, `cli`) never contain business rules. They parse input, call a service or pipeline, and map the result.
- Any pipeline must be extractable into its own service later without touching `core`. If a change would make that impossible, stop and escalate to `qumind-architect`.

## Pipelines are plugins

Each pipeline exposes one registration object (name, input schema, output schema, `run(ctx, input) -> output`) that `core.jobs` discovers. `core.jobs` knows nothing about what a pipeline does.

## Product-agnostic core

See the `CLAUDE.md` vocabulary table. A reviewer must reject any core change that introduces client-product terms. Client-specific mapping (e.g. Lexical → markdown, tenant → namespace) belongs in the **client's** codebase, never in Qumind.

## Configuration

- All runtime configuration comes from pydantic-settings with env prefix `QUMIND_`: `core/config.py` for the engine, and a pipeline-owned settings class (subclassing the shared base in core, e.g. `QUMIND_GROUNDED_GENERATION_*`) for pipeline-only settings (spec D23).
- Model role → server URL + model name is configuration, never code.

## Async

- The API and repos are async (`asyncpg`). Do not call blocking I/O in async paths. Wrap CPU-heavy or blocking work (PDF parsing) in a worker job or `asyncio.to_thread`.

## Escalate to `qumind-architect` when

- adding a new core module or pipeline
- changing the public HTTP API (`/v1`)
- changing the job, webhook, or usage-event contract
- changing anything that affects namespace isolation
- adding a new built-in route that makes a model call

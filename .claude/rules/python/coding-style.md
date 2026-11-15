# Python Coding Style

## Tooling (enforced in CI)

- **ruff** for format + lint (rule sets: `E,F,W,I,B,UP,SIM,RUF,ASYNC,S,PT,N,ANN`), line length 100.
- **mypy --strict** on `qumind/`. No `# type: ignore` without an error code and a reason comment.
- Python **3.12** features are welcome (`type` aliases, PEP 695 generics, `match`).

## Types & data

- Every function is fully annotated. No implicit `Any`.
- Pydantic v2 models for all boundary data (API, jobs, webhooks, model I/O). Use `model_config = ConfigDict(frozen=True, extra="forbid")` by default.
- Internal value objects: `@dataclass(frozen=True, slots=True)`.
- Prefer immutability: return new objects, don't mutate inputs. Use `model_copy(update=...)` for Pydantic.
- Constrained values use `Literal[...]` or `StrEnum`, never bare strings.
- IDs are `uuid.UUID`, times are timezone-aware `datetime` (UTC).

## Structure

- Functions under ~50 lines, files under ~400 lines (800 max); split by responsibility.
- Early returns over deep nesting (max 3 levels).
- No module-level mutable state. Dependencies are passed in (constructor or FastAPI `Depends`), which keeps them testable.
- Define interfaces with `typing.Protocol` in the consuming module; implementations live in `repo.py` or adapters.
- No magic numbers: use named constants or config.

## Async

- `async def` all the way through I/O paths; never call `requests`, `time.sleep`, or sync DB drivers there.
- Use `httpx.AsyncClient` (shared, with timeouts) for model servers and webhooks.
- Bound concurrency with `asyncio.Semaphore`; use `asyncio.TaskGroup` for structured concurrency.

## Errors

- Domain exceptions subclass `qumind.core.errors.QumindError` with a stable `code`.
- Never use bare `except:` or `except Exception: pass`. Catch narrowly and re-raise with context (`raise X from e`).
- Map exceptions to HTTP only in `api/errors.py`.

## Logging

- `structlog` with bound context (`request_id`, `job_id`, `namespace_id`). No `print`.
- Never log secrets, document text, or full prompts above DEBUG.

## Naming

- `snake_case` for functions/variables, `PascalCase` for classes, `UPPER_SNAKE_CASE` for constants.
- Booleans: `is_`, `has_`, `should_`, `can_`.
- Modules are nouns (`chunker.py`); functions are verbs (`chunk_document`).

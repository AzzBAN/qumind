# Dependency Rules

- Manage dependencies **only** with `uv` (`uv add`, `uv add --dev`, `uv lock`). Commit `uv.lock`.
- Never use `pip install` or edit the lockfile by hand.
- Before adding a dependency, check that it's maintained (recent release, active issues), license-compatible (MIT/BSD/Apache-2.0 preferred), and actually needed (YAGNI).
- **Forbidden:** SDKs for hosted model providers (`openai` is allowed **only** as a client for local OpenAI-compatible servers, configured with a local `base_url`; `anthropic`, `google-genai`, `cohere`, `voyageai`, `mistralai` are not allowed). Also forbidden: heavyweight orchestration frameworks (LangChain, LlamaIndex) in `core/`; their abstractions would replace the engine's own.
- Pin compatible ranges in `pyproject.toml` (`>=x.y,<x+1`); exact versions come from `uv.lock`.
- Dev-only tools (pytest, ruff, mypy, testcontainers) go in the `dev` dependency group.

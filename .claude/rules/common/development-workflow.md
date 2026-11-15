# Development Workflow

1. **Spec first.** Non-trivial work traces to `docs/specs/`. If the spec doesn't cover it, update the spec (with the owner's approval) before coding.
2. **Plan.** Multi-step work gets a plan in `docs/plans/YYYY-MM-DD-<topic>.md` with small, verifiable tasks.
3. **Search before writing.** Check for a maintained library before hand-rolling (parsers, chunkers, retry, HMAC). Confirm library APIs against current docs (Context7) rather than memory.
4. **TDD.** Failing test → implementation → refactor (see `testing.md`).
5. **Verify.** Run the full gate locally before claiming done:
   ```bash
   uv run ruff format --check . && uv run ruff check . && uv run mypy qumind && uv run pytest
   ```
   Add `uv run python -m evals.run --suite smoke` for retrieval, prompt, or model changes.
6. **Review.** Dispatch `qa-gatekeeper` per task; `qumind-architect` for the final branch review.
7. **Commit** only when asked, using conventional commits.

Report outcomes honestly: if a check fails or a step was skipped, say so with the output.

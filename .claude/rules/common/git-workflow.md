# Git Workflow

## Commits

```
<type>(<optional scope>): <description>
```

Types: `feat`, `fix`, `refactor`, `docs`, `test`, `chore`, `perf`, `ci`.
Scopes: `core`, `ingestion`, `retrieval`, `topics`, `llm`, `jobs`, `api`, `worker`, `grounding`, `similarity`, `evals`, `db`, `ci`.

- Commit only when the user asks.
- One logical change per commit; never mix migrations with unrelated code.

## Branches & PRs

- Branch from `main`: `feat/<short-name>`, `fix/<short-name>`.
- PR description: summary, linked spec/plan section, test plan, and **eval before/after numbers** for any retrieval, prompt, or model change.
- Before requesting review: `ruff format --check`, `ruff check`, `mypy`, `pytest` (incl. integration), and coverage ≥ 80% all pass.
- Use `git diff main...HEAD` to review the full branch before opening a PR.

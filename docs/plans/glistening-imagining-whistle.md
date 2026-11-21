# Plan: Unblock and start Phase 2 (assessment pipeline)

## Context

Phase 1 is done. The architect has recorded the Phase 2 prerequisites (B28 to B31, tasks P2-00a and P2-00b, owner items O22 to O24) in `docs/plans/2026-11-15-phase-1-2-implementation.md`. That edit is uncommitted. The spec text for D32, §6.13, §6.10, §6.7 and §7 and the D31 amendment rows could not be applied, because the drafts only existed in the architect report, which is not in the repo. This plan covers the next work in order: confirm the owner items, build the prerequisites, close the spec gap, then start the assessment pipeline (Phase 2a). Phase 2b stays blocked on O2, O8, O1 and O9.

Per `CLAUDE.md`, the main session only orchestrates. All code goes through the named project agents, and `qa-gatekeeper` runs after every task.

## Steps

1. **Owner decisions (no agent).** Ask the owner to confirm the architect defaults:
   - O22: extending `PipelineContext` is an internal change, not a job-contract escalation.
   - O23: `max_question_count` is enforced in `prevalidate` and `run`, not in the OpenAPI schema.
   - O24: re-supply the Phase 1 exit report, or approve a fresh design pass for the spec text. Its sub-questions are `unknown_pipeline` 404 vs 422 and the job error codes, I1 (dedicated purge role), I5 (large purge vs `task_timeout_s`) and the lease grace period.
   - Review and commit the plan edit as `docs: record phase 2 prerequisites B28-B31`, only when the owner asks.

2. **P2-00a Pipeline settings base (B30).** `python-coder`, then `qa-gatekeeper`.
   - New `qumind/core/config/pipeline.py` with `PipelineSettings`, re-exported from `qumind/core/config/__init__.py`.
   - Tests first, as listed in the plan under P2-00a (prefix validation, frozen, core ignores `QUMIND_ASSESSMENT_*`).

3. **P2-00b Context ports (B28, B29, B31).** `python-coder`, then `qa-gatekeeper`. Independent of step 2, so it can run in parallel.
   - `CollectionPort`, `PipelineContext.embedding_model` and `scope()`, and `RetrievalPort.usable_topics` in `qumind/core/jobs/pipeline.py` and `context.py`.
   - `CollectionRepo.ids_for_keys` in `qumind/core/documents/repo.py`.
   - `resolve_usable` shared by `TargetedRetriever.retrieve` and `usable_topics` in `qumind/core/retrieval/targeted.py`.
   - `CollectionKeysNotFound` in `qumind/core/jobs/errors.py`.
   - Update every factory construction site: `qumind/core/runtime.py`, `qumind/api/app.py`, `qumind/cli/harness.py`, `tests/fakes/echo_pipeline.py`.
   - Includes the cross-namespace isolation test for `ids_for_keys` and the collection port.

4. **Spec text (O24).** `qumind-architect`, once the owner answers O24.
   - Apply the D32, §6.13, §6.10, §6.7, §7 and D31 text from the re-supplied report, or draft it fresh and bring it to the owner before it enters the spec.
   - Needed before P2-08, because the job error codes feed its failure mapping.

5. **Phase 2a (M2.1 to M2.3).** Each task is `rag-engineer`, then `qa-gatekeeper`.
   - P2-01 schemas and `AssessmentSettings`. Depends on step 2.
   - P2-02 retrieval planning and `prevalidate`. Depends on step 3.
   - P2-03 generation, with versioned prompts in `pipelines/assessment/prompts/`.
   - P2-04 to P2-07 gates: schema, grounding, ambiguity, dedup. Each needs keep and drop fixtures.
   - P2-08 orchestration. Depends on steps 2, 3 and 4.
   - P2-09 API, webhook and CLI wiring, owned by `python-coder`. Includes the OpenAPI snapshot and the webhook snapshot.
   - `qumind-architect` does the review for anything that touches the isolation or job contracts.

6. **Phase 2b (blocked).** P2-10 to P2-13 (golden set, eval metrics, real-model run, exit review) wait on O2 thresholds, O8 audit input, O1 generator and verifier models, and O9 GPU runner.

## Critical files

- `docs/plans/2026-11-15-phase-1-2-implementation.md`: source of truth for tasks, test names and file lists.
- `docs/specs/2026-11-15-qumind-engine-design.md`: target of step 4.
- `qumind/core/jobs/{pipeline,context,errors}.py`, `qumind/core/retrieval/targeted.py`, `qumind/core/documents/repo.py`: step 3. Reuse the existing `DbRetrieval`, `RlsContext` and `InvalidInputError` rather than adding new patterns.

## Verification

- After each task: `uv run ruff format --check . && uv run ruff check . && uv run mypy qumind && uv run pytest`, plus `uv run pytest -m integration` for tasks that touch the DB, run by `qa-gatekeeper`.
- Final per-phase gate: combined coverage at least 80% (`--cov-append --cov-fail-under=80`).
- P2-01 onward: `uv run python -m evals.run --suite smoke`, and OpenAPI and webhook snapshots unchanged unless the task intends it.
- Report failures or skipped steps with the real output.

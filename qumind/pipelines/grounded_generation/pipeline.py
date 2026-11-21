"""The ``grounded_generation`` pipeline (spec §6.8, D34, D35, D37, D41, D42; plans P2B-05/06).

``prevalidate`` (at ``POST /jobs``, no model call), in order: the configured limits (tasks,
collection keys, per task: unique ``task_key``, distinct chunk count, ``count``; then the
total ``count``), the client schema (``core.llm.client_schema``, limits from settings), every
task's instruction (``core.llm.instruction``; the schema's prompt text counts against the same
budget), the collection keys through the context port (B28), one chunk read over every task's
IDs in the resolved scope without a path prefix (D35: unknown, foreign, outside the allow-list,
stale and other-model chunks all become ``chunk_not_found``), then each task's stored source
token total against the budget less the safety margin (B6). Nothing is truncated.

``run`` repeats every check against the configuration and the data as they are now. A
collection or chunk that stopped being served fails the job with ``chunks_unavailable``
before any model call (as D39). Then, per task (bounded by ``task_concurrency``):

1. one call to the job's ``model_role`` (``generate.Generator``), built only from the checked
   schema and the sanitized instruction, over the task's own chunks;
2. the schema and citation checks (``generate.screen_items``), in that order;
3. unless ``verification`` is ``none``, each surviving item's ``data`` is checked by the
   ``verifier`` role (``core.grounding``) against its cited chunks only (bounded by
   ``verification_concurrency``); ``unsupported`` and ``insufficient`` verdicts are rejected
   with matching reason codes (``unsupported`` and ``insufficient``; D42);
4. ``topic_ids`` and ``document_keys`` are derived from the chunks read in this job's scope,
   never from model output.

Failing items go to ``rejected`` with a reason code and are never returned; ``returned <
requested`` is not a failure. ``ModelUnavailable`` surfaces as one exception (the runner
retries); a reply that is still invalid after 2 repairs fails the job
(``structured_output_invalid``, not retried), as in D39.
"""

import json
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Final, assert_never

from qumind.core.config import ModelRole
from qumind.core.grounding.schemas import Evidence, Verdict
from qumind.core.grounding.service import GroundingVerifier
from qumind.core.jobs.concurrency import gather_bounded
from qumind.core.jobs.errors import (
    ChunksNotFound,
    ChunksUnavailable,
    CollectionKeysNotFound,
    InvalidJobInput,
)
from qumind.core.jobs.pipeline import PipelineContext, PipelineRegistration
from qumind.core.llm.client_schema import ClientSchema, validate_client_schema
from qumind.core.llm.instruction import InstructionInvalid, InstructionRule, sanitize_instruction
from qumind.core.retrieval.schemas import ChunksByIds, RetrievalScope, RetrievedChunk, ServedChunk
from qumind.pipelines.grounded_generation.config import GroundedGenerationSettings
from qumind.pipelines.grounded_generation.generate import Candidate, Generator, Rejection
from qumind.pipelines.grounded_generation.schemas import (
    GroundedGenerationGrounding,
    GroundedGenerationInput,
    GroundedGenerationOutput,
    GroundedGenerationRejection,
    GroundedGenerationResult,
    GroundedGenerationTask,
    GroundedGenerationTaskResult,
    GroundingStatus,
    RejectionReason,
)

__all__ = ["NAME", "REGISTRATION", "CheckedInput", "build_registration", "checked_input"]

NAME: Final = "grounded_generation"
TOO_MANY_TASKS_REASON: Final = "too_many_tasks"
TOO_MANY_COLLECTION_KEYS_REASON: Final = "too_many_collection_keys"
DUPLICATE_TASK_KEY_REASON: Final = "duplicate_task_key"
TOO_MANY_CHUNKS_REASON: Final = "too_many_chunks"
COUNT_TOO_LARGE_REASON: Final = "count_too_large"
CONTEXT_TOO_LARGE_REASON: Final = "context_too_large"

type ServedById = Mapping[uuid.UUID, ServedChunk]


@dataclass(frozen=True, slots=True)
class CheckedInput:
    """The input after every limit and content check: what the prompt is built from."""

    schema: ClientSchema
    instructions: tuple[str, ...]  # one sanitized instruction per task, in input order


def build_registration(
    settings: GroundedGenerationSettings,
    *,
    generator: Generator | None = None,
    verifier: GroundingVerifier | None = None,
) -> PipelineRegistration[GroundedGenerationInput, GroundedGenerationOutput]:
    checker = verifier or GroundingVerifier(max_output_tokens=settings.verifier_max_output_tokens)
    writer = generator or Generator(
        verifier_prompt_version=checker.prompt_version,
        max_output_tokens_per_result=settings.max_output_tokens_per_result,
    )
    pipeline = _GroundedGeneration(settings, writer, checker)
    return PipelineRegistration(
        name=NAME,
        input_schema=GroundedGenerationInput,
        output_schema=GroundedGenerationOutput,
        run=pipeline.run,
        prevalidate=pipeline.prevalidate,
        required_roles=frozenset({ModelRole.GENERATOR, ModelRole.VERIFIER}),
    )


class _GroundedGeneration:
    def __init__(
        self,
        settings: GroundedGenerationSettings,
        generator: Generator,
        verifier: GroundingVerifier,
    ) -> None:
        self._settings = settings
        self._generator = generator
        self._verifier = verifier

    async def prevalidate(self, ctx: PipelineContext, job_input: GroundedGenerationInput) -> None:
        checked_input(job_input, self._settings)
        ids = await ctx.collections.ids_for_keys(job_input.collection_keys)
        found = await _read_chunks(ctx, ctx.scope(ids), job_input.tasks)
        if found.missing:
            raise ChunksNotFound(found.missing)
        _check_context(job_input.tasks, _by_id(found), self._settings)

    async def run(
        self, ctx: PipelineContext, job_input: GroundedGenerationInput
    ) -> GroundedGenerationOutput:
        await ctx.checkpoint()
        checked = checked_input(job_input, self._settings)
        served = await _served_now(ctx, job_input)
        _check_context(job_input.tasks, {i: s.chunk for i, s in served.items()}, self._settings)
        run_task = partial(
            self._run_task,
            ctx,
            schema=checked.schema,
            served=served,
            role=ModelRole(job_input.model_role),
            is_verified=job_input.verification == "required",
        )
        results = await gather_bounded(
            self._settings.task_concurrency,
            [
                partial(run_task, task, instruction)
                for task, instruction in zip(job_input.tasks, checked.instructions, strict=True)
            ],
        )
        ctx.logger.info(
            "grounded_generation_completed",
            task_count=len(results),
            requested_count=sum(r.requested for r in results),
            returned_count=sum(r.returned for r in results),
            rejected_count=sum(len(r.rejected) for r in results),
        )
        return GroundedGenerationOutput(
            prompt_version=self._generator.prompt_version, tasks=tuple(results)
        )

    async def _run_task(
        self,
        ctx: PipelineContext,
        task: GroundedGenerationTask,
        instruction: str,
        *,
        schema: ClientSchema,
        served: ServedById,
        role: ModelRole,
        is_verified: bool,
    ) -> GroundedGenerationTaskResult:
        await ctx.checkpoint()
        screened = await self._generator.generate(
            ctx.gateway,
            role=role,
            recorder=ctx.recorder,
            instruction=instruction,
            schema=schema,
            chunks=[served[i].chunk for i in task.chunk_ids],
            count=task.count,
        )
        kept = list(screened.candidates)
        rejections = list(screened.rejections)
        if is_verified:
            verdicts = await self._verify(ctx, kept, served)
            verified: list[Candidate] = []
            for candidate, verdict in zip(kept, verdicts, strict=True):
                reason = _verdict_rejection(verdict)
                if reason is None:
                    verified.append(candidate)
                else:
                    rejections.append(Rejection(candidate.index, reason))
            kept = verified
        status: GroundingStatus = "supported" if is_verified else "unverified"
        results = tuple(_result(c, served, status) for c in kept)
        return GroundedGenerationTaskResult(
            task_key=task.task_key,
            requested=task.count,
            returned=len(results),
            results=results,
            rejected=tuple(
                GroundedGenerationRejection(index=r.index, reason=r.reason)
                for r in sorted(rejections, key=lambda r: r.index)
            ),
        )

    async def _verify(
        self, ctx: PipelineContext, candidates: Sequence[Candidate], served: ServedById
    ) -> list[Verdict]:
        async def verify(candidate: Candidate) -> Verdict:
            await ctx.checkpoint()
            evidence = [Evidence(i, served[i].chunk.text) for i in candidate.chunk_ids]
            verdict = await self._verifier.verify(
                ctx.gateway, _claim(candidate), evidence, recorder=ctx.recorder
            )
            return verdict.verdict

        return await gather_bounded(
            self._settings.verification_concurrency, [partial(verify, c) for c in candidates]
        )


REGISTRATION: Final = build_registration(GroundedGenerationSettings())


def _verdict_rejection(verdict: Verdict) -> RejectionReason | None:
    match verdict:
        case Verdict.SUPPORTED:
            return None
        case Verdict.UNSUPPORTED:
            return "unsupported"
        case Verdict.INSUFFICIENT:
            return "insufficient"
        case _:
            assert_never(verdict)


def _claim(candidate: Candidate) -> str:
    """The item's ``data`` as the claim the verifier judges (untrusted model text; the
    verifier renders it in its own source block)."""
    return json.dumps(candidate.data, ensure_ascii=False, sort_keys=True)


def _result(
    candidate: Candidate, served: ServedById, status: GroundingStatus
) -> GroundedGenerationResult:
    """Provenance from the database: the cited chunks' canonical topics and document keys."""
    cited = [served[i] for i in candidate.chunk_ids]
    return GroundedGenerationResult(
        data=candidate.data,
        source_chunk_ids=candidate.chunk_ids,
        topic_ids=tuple(dict.fromkeys(t for s in cited for t in s.topic_ids)),
        document_keys=tuple(dict.fromkeys(s.chunk.document_key for s in cited)),
        grounding=GroundedGenerationGrounding(status=status),
    )


async def _served_now(ctx: PipelineContext, job_input: GroundedGenerationInput) -> ServedById:
    """The task chunks as served at run time, or ``chunks_unavailable`` (no model call yet)."""
    try:
        ids = await ctx.collections.ids_for_keys(job_input.collection_keys)
    except CollectionKeysNotFound as error:
        raise ChunksUnavailable(collection_keys=error.keys) from error
    found = await _read_chunks(ctx, ctx.scope(ids), job_input.tasks)
    if found.missing:
        raise ChunksUnavailable(chunk_ids=found.missing)
    return {served.chunk.chunk_id: served for served in found.chunks}


# --- checks -----------------------------------------------------------------------------------


def _invalid(reason: str, **data: object) -> InvalidJobInput:
    return InvalidJobInput(data={"reason": reason, **data})


def checked_input(
    job_input: GroundedGenerationInput, settings: GroundedGenerationSettings
) -> CheckedInput:
    """Apply every configured limit and the schema and instruction rules (no I/O)."""
    _check_counts(job_input, settings)
    schema = validate_client_schema(job_input.output_schema, settings.schema_limits)
    instructions = tuple(
        _instruction(task, schema.prompt_chars, settings.max_instruction_chars)
        for task in job_input.tasks
    )
    return CheckedInput(schema=schema, instructions=instructions)


def _check_counts(job_input: GroundedGenerationInput, settings: GroundedGenerationSettings) -> None:
    if len(job_input.tasks) > settings.max_tasks:
        raise _invalid(TOO_MANY_TASKS_REASON, max_tasks=settings.max_tasks)
    if len(job_input.collection_keys) > settings.max_collection_keys:
        raise _invalid(
            TOO_MANY_COLLECTION_KEYS_REASON, max_collection_keys=settings.max_collection_keys
        )
    seen: set[str] = set()
    for task in job_input.tasks:
        if task.task_key in seen:
            raise _invalid(DUPLICATE_TASK_KEY_REASON, task_key=task.task_key)
        seen.add(task.task_key)
        if len(task.chunk_ids) > settings.max_chunks_per_task:
            raise _invalid(
                TOO_MANY_CHUNKS_REASON,
                task_key=task.task_key,
                max_chunks_per_task=settings.max_chunks_per_task,
            )
        if task.count > settings.max_count_per_task:
            raise _invalid(
                COUNT_TOO_LARGE_REASON,
                task_key=task.task_key,
                max_count_per_task=settings.max_count_per_task,
            )
    total = sum(task.count for task in job_input.tasks)
    if total > settings.max_total_count:
        raise _invalid(
            COUNT_TOO_LARGE_REASON, total_count=total, max_total_count=settings.max_total_count
        )


def _instruction(task: GroundedGenerationTask, schema_chars: int, max_chars: int) -> str:
    """The task's instruction ready for its task block; the schema's prompt text shares the
    budget (spec §6.8, client schema)."""
    try:
        return sanitize_instruction(task.instruction, max_chars=max_chars - schema_chars)
    except InstructionInvalid as error:
        data: dict[str, object] = {**error.data, "task_key": task.task_key}
        if error.rule is InstructionRule.TOO_LONG:
            data["max_instruction_chars"] = max_chars
            data["schema_prompt_chars"] = schema_chars
        raise InvalidJobInput(data=data) from error


async def _read_chunks(
    ctx: PipelineContext, scope: RetrievalScope, tasks: Sequence[GroundedGenerationTask]
) -> ChunksByIds:
    """One read for every task's chunks: no path prefix, so any served chunk of the listed
    collections qualifies (D35)."""
    return await ctx.chunks.by_ids(scope, [i for task in tasks for i in task.chunk_ids])


def _by_id(found: ChunksByIds) -> dict[uuid.UUID, RetrievedChunk]:
    return {served.chunk.chunk_id: served.chunk for served in found.chunks}


def _check_context(
    tasks: Sequence[GroundedGenerationTask],
    chunks: Mapping[uuid.UUID, RetrievedChunk],
    settings: GroundedGenerationSettings,
) -> None:
    budget = settings.context_budget_tokens
    for task in tasks:
        tokens = sum(chunks[i].token_count for i in task.chunk_ids)
        if tokens > budget:
            raise _invalid(
                CONTEXT_TOO_LARGE_REASON,
                task_key=task.task_key,
                tokens=tokens,
                budget_tokens=budget,
            )

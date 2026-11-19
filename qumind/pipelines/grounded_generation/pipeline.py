"""The ``grounded_generation`` pipeline (spec §6.8 block 2, D34, D35, D37; plan P2B-05).

``prevalidate`` (at ``POST /jobs``, no model call), in order: the configured limits (tasks,
collection keys, per task: unique ``task_key``, distinct chunk count, ``count``; then the
total ``count``), the client schema (``core.llm.client_schema``, limits from settings), every
task's instruction (``core.llm.instruction``; the schema's prompt text counts against the same
budget), the collection keys through the context port (B28), one chunk read over every task's
IDs in the resolved scope without a path prefix (D35: unknown, foreign, outside the allow-list,
stale and other-model chunks all become ``chunk_not_found``), then each task's stored source
token total against the budget less the safety margin (B6). Nothing is truncated.

``run`` is plan P2B-06. Until it lands the pipeline is not in the ``qumind.pipelines`` entry
point, so no deployment accepts a job that could only fail; ``run`` refuses with
``pipeline_not_available`` before any model call if it is reached through an explicit
registration.
"""

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from qumind.core.errors import ConfigurationError
from qumind.core.jobs.errors import ChunksNotFound, InvalidJobInput
from qumind.core.jobs.pipeline import PipelineContext, PipelineRegistration
from qumind.core.llm.client_schema import ClientSchema, validate_client_schema
from qumind.core.llm.instruction import InstructionInvalid, InstructionRule, sanitize_instruction
from qumind.core.retrieval.schemas import ChunksByIds, RetrievalScope, RetrievedChunk
from qumind.pipelines.grounded_generation.config import GroundedGenerationSettings
from qumind.pipelines.grounded_generation.schemas import (
    GroundedGenerationInput,
    GroundedGenerationOutput,
    GroundedGenerationTask,
)

__all__ = ["NAME", "REGISTRATION", "CheckedInput", "GenerationNotAvailable", "build_registration"]

NAME: Final = "grounded_generation"
TOO_MANY_TASKS_REASON: Final = "too_many_tasks"
TOO_MANY_COLLECTION_KEYS_REASON: Final = "too_many_collection_keys"
DUPLICATE_TASK_KEY_REASON: Final = "duplicate_task_key"
TOO_MANY_CHUNKS_REASON: Final = "too_many_chunks"
COUNT_TOO_LARGE_REASON: Final = "count_too_large"
CONTEXT_TOO_LARGE_REASON: Final = "context_too_large"


class GenerationNotAvailable(ConfigurationError):  # noqa: N818  # mirrors NamespaceNotFound naming
    """``run`` is not implemented yet (plan P2B-06); the pipeline is not in the entry point."""

    code = "pipeline_not_available"
    default_message = "This pipeline is not available yet"


@dataclass(frozen=True, slots=True)
class CheckedInput:
    """The input after every limit and content check: ready for the prompt (P2B-06)."""

    schema: ClientSchema
    instructions: tuple[str, ...]  # one sanitized instruction per task, in input order


def build_registration(
    settings: GroundedGenerationSettings,
) -> PipelineRegistration[GroundedGenerationInput, GroundedGenerationOutput]:
    pipeline = _GroundedGeneration(settings)
    return PipelineRegistration(
        name=NAME,
        input_schema=GroundedGenerationInput,
        output_schema=GroundedGenerationOutput,
        run=pipeline.run,
        prevalidate=pipeline.prevalidate,
    )


class _GroundedGeneration:
    def __init__(self, settings: GroundedGenerationSettings) -> None:
        self._settings = settings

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
        raise GenerationNotAvailable(data={"pipeline": NAME})


REGISTRATION: Final = build_registration(GroundedGenerationSettings())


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

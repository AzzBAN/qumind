"""The ``grounding_check`` pipeline (spec §6.8 block 3, D34, D35; plan P2B-04).

``prevalidate`` (at ``POST /jobs``, no model call), in order: the configured limits (items,
collection keys, per item: unique ``item_key``, chunk count, claim text and length), the
collection keys through the context port (B28), one chunk read over every item's IDs in the
resolved scope without a path prefix (D35: unknown, foreign, outside the allow-list, stale and
other-model chunks all become ``chunk_not_found``), then each item's source token total.

``run`` repeats every check against the data as it is now. A chunk or collection that stopped
being served since submission fails the job with ``chunks_unavailable`` before any model call.
Each item is then verified by ``core.grounding`` with only its own chunks; items run with
bounded concurrency, results keep input order, and the job checkpoints before every item. A
transient model failure surfaces as ``ModelUnavailable`` (never an exception group), so the
job runner retries the attempt.
"""

import asyncio
import uuid
from collections.abc import Mapping, Sequence
from typing import Final

from qumind.core.grounding.errors import ClaimInvalid, ClaimRule
from qumind.core.grounding.schemas import ClaimVerdict, Evidence
from qumind.core.grounding.service import GroundingVerifier, sanitize_claim
from qumind.core.jobs.errors import (
    ChunksNotFound,
    ChunksUnavailable,
    CollectionKeysNotFound,
    InvalidJobInput,
    JobCancelled,
)
from qumind.core.jobs.pipeline import PipelineContext, PipelineRegistration
from qumind.core.llm.errors import ModelUnavailable
from qumind.core.retrieval.schemas import ChunksByIds, RetrievalScope, RetrievedChunk
from qumind.pipelines.grounding_check.config import GroundingCheckSettings
from qumind.pipelines.grounding_check.schemas import (
    GroundingCheckInput,
    GroundingCheckItem,
    GroundingCheckItemResult,
    GroundingCheckOutput,
)

__all__ = ["NAME", "REGISTRATION", "build_registration"]

NAME: Final = "grounding_check"
TOO_MANY_ITEMS_REASON: Final = "too_many_items"
TOO_MANY_COLLECTION_KEYS_REASON: Final = "too_many_collection_keys"
DUPLICATE_ITEM_KEY_REASON: Final = "duplicate_item_key"
TOO_MANY_CHUNKS_REASON: Final = "too_many_chunks"
CONTEXT_TOO_LARGE_REASON: Final = "context_too_large"

# Surfaced first when several items fail at once: a purge, then a retryable model failure.
_ERROR_PRIORITY: Final = (JobCancelled, ModelUnavailable)


def build_registration(
    settings: GroundingCheckSettings, verifier: GroundingVerifier | None = None
) -> PipelineRegistration[GroundingCheckInput, GroundingCheckOutput]:
    pipeline = _GroundingCheck(
        settings, verifier or GroundingVerifier(max_output_tokens=settings.max_output_tokens)
    )
    return PipelineRegistration(
        name=NAME,
        input_schema=GroundingCheckInput,
        output_schema=GroundingCheckOutput,
        run=pipeline.run,
        prevalidate=pipeline.prevalidate,
    )


class _GroundingCheck:
    def __init__(self, settings: GroundingCheckSettings, verifier: GroundingVerifier) -> None:
        self._settings = settings
        self._verifier = verifier

    async def prevalidate(self, ctx: PipelineContext, job_input: GroundingCheckInput) -> None:
        _checked_claims(job_input, self._settings)
        ids = await ctx.collections.ids_for_keys(job_input.collection_keys)
        found = await _read_chunks(ctx, ctx.scope(ids), job_input.items)
        if found.missing:
            raise ChunksNotFound(found.missing)
        _check_context(job_input.items, _by_id(found), self._settings)

    async def run(
        self, ctx: PipelineContext, job_input: GroundingCheckInput
    ) -> GroundingCheckOutput:
        await ctx.checkpoint()
        claims = _checked_claims(job_input, self._settings)
        try:
            ids = await ctx.collections.ids_for_keys(job_input.collection_keys)
        except CollectionKeysNotFound as error:
            raise ChunksUnavailable(collection_keys=error.keys) from error
        found = await _read_chunks(ctx, ctx.scope(ids), job_input.items)
        if found.missing:
            raise ChunksUnavailable(chunk_ids=found.missing)
        chunks = _by_id(found)
        _check_context(job_input.items, chunks, self._settings)
        verdicts = await self._verify_all(ctx, job_input.items, claims, chunks)
        ctx.logger.info(
            "grounding_check_completed",
            item_count=len(verdicts),
            supported_count=sum(v.verdict == "supported" for v in verdicts),
        )
        return GroundingCheckOutput(
            prompt_version=self._verifier.prompt_version,
            items=tuple(
                GroundingCheckItemResult(
                    item_key=item.item_key,
                    verdict=verdict.verdict.value,
                    reason=verdict.reason,
                    relied_on_chunk_ids=verdict.relied_on_chunk_ids,
                )
                for item, verdict in zip(job_input.items, verdicts, strict=True)
            ),
        )

    async def _verify_all(
        self,
        ctx: PipelineContext,
        items: Sequence[GroundingCheckItem],
        claims: Sequence[str],
        chunks: Mapping[uuid.UUID, RetrievedChunk],
    ) -> list[ClaimVerdict]:
        slots = asyncio.Semaphore(self._settings.item_concurrency)

        async def verify(item: GroundingCheckItem, claim: str) -> ClaimVerdict:
            async with slots:
                await ctx.checkpoint()
                evidence = [Evidence(i, chunks[i].text) for i in item.chunk_ids]
                return await self._verifier.verify(
                    ctx.gateway, claim, evidence, recorder=ctx.recorder
                )

        try:
            async with asyncio.TaskGroup() as group:
                tasks = [
                    group.create_task(verify(item, claim))
                    for item, claim in zip(items, claims, strict=True)
                ]
        except ExceptionGroup as failed:
            raise _surfaced(failed) from failed
        return [task.result() for task in tasks]


REGISTRATION: Final = build_registration(GroundingCheckSettings())


# --- checks -----------------------------------------------------------------------------------


def _invalid(reason: str, **data: object) -> InvalidJobInput:
    return InvalidJobInput(data={"reason": reason, **data})


def _checked_claims(
    job_input: GroundingCheckInput, settings: GroundingCheckSettings
) -> tuple[str, ...]:
    """Apply every configured limit; return each item's claim ready for the prompt."""
    if len(job_input.items) > settings.max_items:
        raise _invalid(TOO_MANY_ITEMS_REASON, max_items=settings.max_items)
    if len(job_input.collection_keys) > settings.max_collection_keys:
        raise _invalid(
            TOO_MANY_COLLECTION_KEYS_REASON, max_collection_keys=settings.max_collection_keys
        )
    seen: set[str] = set()
    claims: list[str] = []
    for item in job_input.items:
        if item.item_key in seen:
            raise _invalid(DUPLICATE_ITEM_KEY_REASON, item_key=item.item_key)
        seen.add(item.item_key)
        if len(item.chunk_ids) > settings.max_chunks_per_item:
            raise _invalid(
                TOO_MANY_CHUNKS_REASON,
                item_key=item.item_key,
                max_chunks_per_item=settings.max_chunks_per_item,
            )
        claims.append(_claim(item, settings.max_claim_chars))
    return tuple(claims)


def _claim(item: GroundingCheckItem, max_chars: int) -> str:
    try:
        return sanitize_claim(item.claim, max_chars=max_chars)
    except ClaimInvalid as error:
        data: dict[str, object] = {**error.data, "item_key": item.item_key}
        if error.rule is ClaimRule.TOO_LONG:
            data["max_claim_chars"] = max_chars
        raise InvalidJobInput(data=data) from error


async def _read_chunks(
    ctx: PipelineContext, scope: RetrievalScope, items: Sequence[GroundingCheckItem]
) -> ChunksByIds:
    """One read for every item's chunks: no path prefix, so any served chunk of the listed
    collections qualifies (D35)."""
    return await ctx.chunks.by_ids(scope, [i for item in items for i in item.chunk_ids])


def _by_id(found: ChunksByIds) -> dict[uuid.UUID, RetrievedChunk]:
    return {served.chunk.chunk_id: served.chunk for served in found.chunks}


def _check_context(
    items: Sequence[GroundingCheckItem],
    chunks: Mapping[uuid.UUID, RetrievedChunk],
    settings: GroundingCheckSettings,
) -> None:
    limit = settings.max_source_tokens_per_item
    for item in items:
        tokens = sum(chunks[i].token_count for i in item.chunk_ids)
        if tokens > limit:
            raise _invalid(
                CONTEXT_TOO_LARGE_REASON,
                item_key=item.item_key,
                tokens=tokens,
                max_source_tokens_per_item=limit,
            )


def _surfaced(failed: ExceptionGroup[Exception]) -> Exception:
    """The one error the job runner should see from a failed batch of items."""
    leaves: list[Exception] = []
    pending: list[Exception] = [failed]
    while pending:
        error = pending.pop(0)
        if isinstance(error, ExceptionGroup):
            pending[:0] = list(error.exceptions)
        else:
            leaves.append(error)
    for kind in _ERROR_PRIORITY:
        match = next((e for e in leaves if isinstance(e, kind)), None)
        if match is not None:
            return match
    return leaves[0]

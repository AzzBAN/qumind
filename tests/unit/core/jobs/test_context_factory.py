"""``PipelineContextFactory`` stamps the active embedding model on every context (plan B29)."""

import uuid
from contextlib import AbstractAsyncContextManager
from typing import Any

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.config import ModelRetrySettings
from qumind.core.db.rls import RlsContext
from qumind.core.jobs.context import PipelineContextFactory
from qumind.core.llm.gateway import ModelGateway
from qumind.core.metering.schemas import UsageSourceRef
from qumind.core.retrieval.targeted import TargetedRetriever

NAMESPACE_ID = uuid.UUID("11111111-1111-1111-1111-111111111111")
JOB_ID = uuid.UUID("22222222-2222-2222-2222-222222222222")
COLLECTION_ID = uuid.UUID("33333333-3333-3333-3333-333333333333")
MODEL = "embed-v1"


class _Db:
    def unit_of_work(self, context: RlsContext) -> AbstractAsyncContextManager[AsyncSession]:
        raise AssertionError("no query expected")


class _Recorders:
    def recorder_for(self, source: UsageSourceRef) -> Any:
        return object()


class _Topics:
    async def resolve_topic_ids(self, *args: object, **kwargs: object) -> Any:
        raise AssertionError("no query expected")


def _factory(client: httpx.AsyncClient) -> PipelineContextFactory:
    return PipelineContextFactory(
        db=_Db(),
        gateway=ModelGateway(models={}, retry=ModelRetrySettings(), client=client),
        recorders=_Recorders(),
        targeted=TargetedRetriever(_Topics()),
        embedding_model=MODEL,
    )


async def test_attempt_context_carries_active_embedding_model() -> None:
    async with httpx.AsyncClient() as client:
        ctx = _factory(client).for_attempt(NAMESPACE_ID, JOB_ID, 1)

    assert ctx.embedding_model == MODEL
    assert ctx.scope((COLLECTION_ID,)).embedding_model == MODEL


async def test_prevalidate_context_carries_same_embedding_model() -> None:
    async with httpx.AsyncClient() as client:
        factory = _factory(client)
        attempt = factory.for_attempt(NAMESPACE_ID, JOB_ID, 1)
        prevalidate = factory.for_prevalidate(NAMESPACE_ID)

    assert prevalidate.embedding_model == attempt.embedding_model == MODEL
    assert prevalidate.scope((COLLECTION_ID,)).namespace_id == NAMESPACE_ID

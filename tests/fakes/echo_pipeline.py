"""Test-only ``echo`` pipeline (plan B22): runs retrieval and returns the chunk IDs.

Never registered in production entry points; tests hand ``ECHO_PIPELINE`` to a registry.
"""

import uuid

from pydantic import BaseModel, ConfigDict, Field

from qumind.core.jobs.pipeline import PipelineContext, PipelineRegistration
from qumind.core.retrieval.budget import TokenBudget
from qumind.core.retrieval.schemas import RetrievalScope

__all__ = ["ECHO_PIPELINE", "EchoInput", "EchoOutput"]

DEFAULT_ECHO_BUDGET_TOKENS = 4000


class EchoInput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    collection_ids: tuple[uuid.UUID, ...] = Field(min_length=1)
    embedding_model: str = Field(min_length=1)
    max_tokens: int = Field(default=DEFAULT_ECHO_BUDGET_TOKENS, ge=1)
    collection_keys: tuple[str, ...] = ()


class EchoOutput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_ids: tuple[uuid.UUID, ...]
    strategy: str


async def run_echo(ctx: PipelineContext, job_input: EchoInput) -> EchoOutput:
    await ctx.checkpoint()
    scope = RetrievalScope(
        namespace_id=ctx.namespace_id,
        collection_ids=job_input.collection_ids,
        embedding_model=job_input.embedding_model,
    )
    context = await ctx.retrieval.plan(scope, TokenBudget(job_input.max_tokens))
    ctx.logger.info("echo_retrieved", chunk_count=len(context.chunks))
    await ctx.checkpoint()
    return EchoOutput(
        chunk_ids=tuple(chunk.chunk_id for chunk in context.chunks),
        strategy=context.metadata.strategy,
    )


async def prevalidate_echo(ctx: PipelineContext, job_input: EchoInput) -> None:
    """Resolve any named collection keys, so an unknown key is a 422 at submission (B28)."""
    if job_input.collection_keys:
        await ctx.collections.ids_for_keys(job_input.collection_keys)


ECHO_PIPELINE = PipelineRegistration(
    name="echo",
    input_schema=EchoInput,
    output_schema=EchoOutput,
    run=run_echo,
    prevalidate=prevalidate_echo,
)

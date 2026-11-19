"""``/v1/namespaces/{namespace}/retrievals``: sync chunk retrieval (option B, P1)."""

import uuid
from typing import Annotated, Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field
from pydantic.json_schema import SkipJsonSchema

from qumind.api.deps import RetrievalApiOperations, get_retrievals, require_client_app
from qumind.api.v1.keys import EXTERNAL_KEY_MAX_LENGTH, ExternalKey
from qumind.api.v1.responses import (
    AUTH_NOTE,
    BAD_REQUEST,
    INTERNAL,
    ISOLATION_NOTE,
    TOO_LARGE,
    UNAUTHORIZED,
    error,
    invalid,
)
from qumind.core.auth.schemas import ClientApp
from qumind.core.jobs.retrievals import RetrievalQuery, RetrievalResult
from qumind.core.retrieval.schemas import StrategyName

router = APIRouter(prefix="/namespaces/{namespace}", tags=["retrieval"])

MAX_PATH_PREFIX_KEYS = 32
MAX_TOPIC_IDS = 100
MAX_RECENT_TOPIC_IDS = 200

_NOT_FOUND = error(
    "`namespace_not_found` (no such namespace for this client app, including other client apps' "
    "namespaces and namespaces being deleted)"
)
_NOT_READY = error(
    "`content_not_ready`: no document in the named collections is indexed yet. This is "
    "checked before the topics, so it wins over `no_usable_topics`"
)
_INVALID = invalid(
    "`validation_error`. `data.reason` is one of `collection_keys_not_found` "
    "(`data.collection_keys` lists them), `scope_too_large` (a forced `full_scope` does not fit; "
    "`data.total_tokens` and `data.budget_tokens`), `no_usable_topics`, `token_budget_too_large`, "
    "`too_many_collection_keys`, `topic_ids_required`, `field_not_allowed` (`data.fields`), "
    "`input_schema_invalid` (a malformed field; `data.errors` lists them)"
)


class RetrievalRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    collection_keys: list[
        Annotated[str, Field(min_length=1, max_length=EXTERNAL_KEY_MAX_LENGTH)]
    ] = Field(
        min_length=1,
        description="Keys of the collections to read (your own keys). At most "
        "`QUMIND_RETRIEVAL__MAX_COLLECTION_KEYS` (default 20); an unknown key fails the "
        "whole request",
        examples=[["handbook"]],
    )
    strategy: Literal["auto", "full_scope", "coverage", "targeted"] = Field(
        default="auto",
        description="`auto`: every served chunk when the scope fits the budget, otherwise "
        "`coverage`. `full_scope`, `coverage` and `targeted` force one strategy; a forced "
        "`full_scope` that does not fit fails. The set may grow, so tolerate new values",
        examples=["auto"],
    )
    path_prefix: list[Annotated[str, Field(min_length=1, max_length=EXTERNAL_KEY_MAX_LENGTH)]] = (
        Field(
            default_factory=list,
            max_length=MAX_PATH_PREFIX_KEYS,
            description="Only documents under this path, in every listed collection",
            examples=[["part-2"]],
        )
    )
    topic_ids: list[uuid.UUID] = Field(
        default_factory=list,
        max_length=MAX_TOPIC_IDS,
        description=f"Topics to target: required (1 to {MAX_TOPIC_IDS}) for `targeted`, not "
        "allowed otherwise. Unknown, out-of-scope and orphaned IDs are dropped and listed in "
        "`metadata.dropped_topic_ids`",
        examples=[["5b1c0a0e-6d0f-4a9b-9a53-0c7d6a2f3e11"]],
    )
    recent_topic_ids: list[uuid.UUID] = Field(
        default_factory=list,
        max_length=MAX_RECENT_TOPIC_IDS,
        description=f"Topics used recently (up to {MAX_RECENT_TOPIC_IDS}); `coverage` and `auto` "
        "rotate away from them",
        examples=[[]],
    )
    token_budget: int | None = Field(
        default=None,
        ge=1,
        description="Most tokens of chunk text to return. At most `QUMIND_RETRIEVAL__MAX_TOKENS` "
        "(default 32000), which is also the default",
        examples=[6000],
    )
    max_groups: int | None = Field(
        default=None,
        ge=1,
        description="Most top-level path groups `coverage` may represent; `coverage` and `auto` "
        "only",
        examples=[None],
    )
    include_text: bool = Field(
        default=False,
        description="Return each chunk's `text`. Off by default to keep the response small",
        examples=[False],
    )


class ChunkResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_id: uuid.UUID = Field(
        description="The chunk ID; valid only while its document's served version is current",
        examples=["9d1f0c52-3c54-4f0e-8f4a-0a8a0e3c1b21"],
    )
    collection_key: str = Field(description="Key of the chunk's collection", examples=["handbook"])
    document_key: str = Field(description="Key of the chunk's document", examples=["doc-1"])
    ordinal: int = Field(description="Position of the chunk in its document", examples=[3])
    heading_trail: list[str] = Field(
        description="Headings above the chunk, outermost first", examples=[["Safety"]]
    )
    path_keys: list[str] = Field(
        description="Keys of the document's path, top level first",
        examples=[["part-2", "section-1"]],
    )
    token_count: int = Field(description="Tokens of chunk text, as budgeted", examples=[412])
    topic_ids: list[uuid.UUID] = Field(
        description="Canonical IDs of the topics linked to this chunk, derived by Qumind",
        examples=[["5b1c0a0e-6d0f-4a9b-9a53-0c7d6a2f3e11"]],
    )
    text: str | SkipJsonSchema[None] = Field(
        default=None,
        description="The chunk text; present only when `include_text` is true",
        examples=["Wear gloves when handling samples."],
    )


class RetrievalMetadataResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    dropped_topic_ids: list[uuid.UUID] = Field(
        description="Requested topics `targeted` could not use (unknown, out of scope, orphaned)",
        examples=[[]],
    )
    uncovered_group_keys: list[str] = Field(
        description="Top-level path groups `coverage` could not represent", examples=[[]]
    )
    total_tokens: int = Field(description="Tokens of the returned chunks", examples=[5800])
    budget_tokens: int = Field(description="The token budget that applied", examples=[6000])


class RetrievalResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    strategy_used: StrategyName = Field(
        description="The strategy that ran (`auto` resolves to `full_scope` or `coverage`)",
        examples=["full_scope"],
    )
    embedding_model: str = Field(
        description="The active embedding model; only chunks embedded with it are returned",
        examples=["embedder-v1"],
    )
    chunks: list[ChunkResponse] = Field(description="Chunks in reading order")
    metadata: RetrievalMetadataResponse = Field(
        description="What was dropped or left uncovered, and the token totals"
    )


def _to_query(body: RetrievalRequest) -> RetrievalQuery:
    return RetrievalQuery(
        collection_keys=body.collection_keys,
        strategy=body.strategy,
        token_budget=body.token_budget,
        path_prefix=body.path_prefix,
        topic_ids=body.topic_ids,
        recent_topic_ids=body.recent_topic_ids,
        max_groups=body.max_groups,
    )


def _to_response(result: RetrievalResult, *, include_text: bool) -> RetrievalResponse:
    return RetrievalResponse(
        strategy_used=result.strategy_used,
        embedding_model=result.embedding_model,
        chunks=[
            ChunkResponse(
                chunk_id=c.chunk_id,
                collection_key=c.collection_key,
                document_key=c.document_key,
                ordinal=c.ordinal,
                heading_trail=list(c.heading_trail),
                path_keys=list(c.path_keys),
                token_count=c.token_count,
                topic_ids=list(c.topic_ids),
                text=c.text if include_text else None,
            )
            for c in result.chunks
        ],
        metadata=RetrievalMetadataResponse(
            dropped_topic_ids=list(result.dropped_topic_ids),
            uncovered_group_keys=list(result.uncovered_group_keys),
            total_tokens=result.total_tokens,
            budget_tokens=result.budget_tokens,
        ),
    )


@router.post(
    "/retrievals",
    summary="Retrieve chunks",
    description=(
        "Selects chunks from one or more collections with a retrieval strategy and returns "
        "them with their collection, document, path, canonical topic IDs and, on request, "
        "their text. Synchronous and read-only: it makes no model call, has no side effects "
        "and takes no `idempotency_key`; `POST` is used only because of the body. Nothing is "
        "ever truncated: the result fits `token_budget` or the request fails.\n\n"
        "**Strategies.** `auto` returns every served chunk when the scope fits the budget and "
        "otherwise spreads the budget over every top-level path group (`coverage`). A forced "
        "`full_scope` that does not fit fails with `scope_too_large`. `targeted` needs "
        "`topic_ids`; unknown, out-of-scope and orphaned ones are dropped and reported in "
        "`metadata.dropped_topic_ids`, and if none is usable the request fails with "
        "`no_usable_topics`. Free-text similarity search is not available yet.\n\n"
        "**Chunk IDs** stay valid only while their document's served version is current; "
        "after a re-index or delete they are gone.\n\n"
        f"**Auth.** {AUTH_NOTE}\n\n"
        f"**Namespace rules.** {ISOLATION_NOTE} Frozen namespaces can be read. Only the "
        "listed collections are read, and only chunks embedded with the active model.\n\n"
        "**Side effects.** None.\n\n"
        "**Errors.** `404 namespace_not_found`, `409 content_not_ready`, "
        "`422 validation_error` (see `data.reason`)."
    ),
    response_model=RetrievalResponse,
    # Only so `text` is omitted when `include_text` is false. Do not rely on it for a future
    # nullable field: it would silently vanish from the response too.
    response_model_exclude_none=True,
    responses={
        400: BAD_REQUEST,
        401: UNAUTHORIZED,
        404: _NOT_FOUND,
        409: _NOT_READY,
        413: TOO_LARGE,
        422: _INVALID,
        500: INTERNAL,
    },
)
async def retrieve_chunks(
    namespace: ExternalKey,
    body: RetrievalRequest,
    client_app: Annotated[ClientApp, Depends(require_client_app)],
    retrievals: Annotated[RetrievalApiOperations, Depends(get_retrievals)],
) -> RetrievalResponse:
    result = await retrievals.retrieve(client_app.id, namespace, _to_query(body))
    return _to_response(result, include_text=body.include_text)

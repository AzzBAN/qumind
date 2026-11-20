"""``/v1/namespaces/{namespace}/similarity/pairs``: sync pairwise similarity (spec §6.8 block 4)."""

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field

from qumind.api.deps import SimilarityApiOperations, get_similarity, require_client_app
from qumind.api.errors import ErrorEnvelope
from qumind.api.v1.keys import ExternalKey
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
from qumind.core.similarity.schemas import DEFAULT_MAX_PAIRS, SimilarityRequest, SimilarityResult

router = APIRouter(prefix="/namespaces/{namespace}", tags=["similarity"])

_NOT_FOUND = error(
    "`namespace_not_found` (no such namespace for this client app, including other client apps' "
    "namespaces and namespaces being deleted)"
)
_FROZEN = error("`namespace_frozen`: this namespace is frozen and cannot run similarity calls")
_INVALID = invalid(
    "`validation_error`. `data.reason` is one of `too_many_texts`, `text_too_long`, "
    "`total_too_large`, `max_pairs_too_large`, `input_schema_invalid` (`data.errors` lists the "
    "malformed fields)"
)
_UNAVAILABLE: dict[str, Any] = {
    "model": ErrorEnvelope,
    "description": (
        "`model_unavailable`: the embedding model service is temporarily unavailable after "
        "retries; wait the number of seconds in the `Retry-After` header"
    ),
    "headers": {
        "Retry-After": {
            "description": "Suggested seconds to wait before retrying",
            "schema": {"type": "integer", "minimum": 1},
        }
    },
}


class SimilarityPairsRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    texts: list[str] = Field(
        min_length=1,
        description=(
            "Texts to embed and compare. At most `QUMIND_SIMILARITY__MAX_TEXTS` (default 200) "
            "items, each at most `QUMIND_SIMILARITY__MAX_TEXT_CHARS` (default 2000) characters "
            "and at most `QUMIND_SIMILARITY__MAX_TOTAL_CHARS` (default 100000) characters in "
            "total. Neither stored nor logged"
        ),
        examples=[["Photosynthesis converts light into chemical energy.", "Plants use light."]],
    )
    against: list[str] | None = Field(
        default=None,
        min_length=1,
        description=(
            "Optional second list of texts, subject to the same per-list limits as `texts`. "
            "When omitted or null, `texts` is compared with itself (`0 <= a < b < len(texts)`); "
            "when supplied, pairs are cross-set `(a, b)` with `a` indexing `texts` and `b` "
            "indexing `against`"
        ),
        examples=[None],
    )
    min_score: float = Field(
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description=(
            "Required minimum cosine similarity in `[0.0, 1.0]` for a pair to be returned. "
            "Qumind has no server default because cosine scores are not comparable across "
            "embedding models"
        ),
        examples=[0.85],
    )
    max_pairs: int = Field(
        default=DEFAULT_MAX_PAIRS,
        ge=1,
        description=(
            "Most pairs to return, after sorting by score descending. At most "
            "`QUMIND_SIMILARITY__MAX_PAIRS` (default 1000)"
        ),
        examples=[200],
    )


class SimilarityPairResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    a: int = Field(ge=0, description="Zero-based index into `texts`", examples=[0])
    b: int = Field(
        ge=0,
        description=(
            "Zero-based index into `against` when supplied, otherwise into `texts` (`a < b`)"
        ),
        examples=[1],
    )
    score: float = Field(
        ge=-1.0,
        le=1.0,
        allow_inf_nan=False,
        description="Cosine similarity of the two texts under `embedding_model`",
        examples=[0.93],
    )


class SimilarityPairsResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    embedding_model: str = Field(
        description=(
            "The active embedding model used to compute scores; recalibrate `min_score` when "
            "this changes"
        ),
        examples=["embedder-v1"],
    )
    pairs: list[SimilarityPairResponse] = Field(
        description="Pairs meeting `min_score`, ordered by `score` descending, then `a`, then `b`"
    )


def _parse_request_id(request: Request) -> uuid.UUID | None:
    raw: object = request.scope.get("state", {}).get("request_id")
    if not isinstance(raw, str):
        return None
    try:
        return uuid.UUID(raw)
    except ValueError:
        return None


def _to_request(body: SimilarityPairsRequest) -> SimilarityRequest:
    return SimilarityRequest(
        texts=tuple(body.texts),
        against=tuple(body.against) if body.against is not None else None,
        min_score=body.min_score,
        max_pairs=body.max_pairs,
    )


def _to_response(result: SimilarityResult) -> SimilarityPairsResponse:
    return SimilarityPairsResponse(
        embedding_model=result.embedding_model,
        pairs=[
            SimilarityPairResponse(a=pair.a, b=pair.b, score=pair.score) for pair in result.pairs
        ],
    )


@router.post(
    "/similarity/pairs",
    summary="Score pairwise text similarity",
    description=(
        "Embeds client-supplied texts with the active embedding model and returns index pairs "
        "whose cosine similarity is at least `min_score`, sorted by score descending (tie-broken "
        "by `a`, then `b`) and capped at `max_pairs`. Synchronous: takes no `idempotency_key` "
        "and reads no stored documents or collections. Submitted text is neither stored nor "
        "logged.\n\n"
        "**Threshold ownership.** Cosine scores depend on the embedding model, so `min_score` "
        "is required with no default; use the returned `embedding_model` to detect model "
        "changes and recalibrate.\n\n"
        f"**Auth.** {AUTH_NOTE}\n\n"
        f"**Namespace rules.** {ISOLATION_NOTE} Frozen namespaces reject similarity calls "
        "with `409 namespace_frozen`.\n\n"
        "**Side effects.** Records model usage against the namespace (`source = request`).\n\n"
        "**Errors.** `404 namespace_not_found`, `409 namespace_frozen`, `422 validation_error` "
        "(see `data.reason`), `429 rate_limited`, `503 model_unavailable` (with `Retry-After`)."
    ),
    response_model=SimilarityPairsResponse,
    responses={
        400: BAD_REQUEST,
        401: UNAUTHORIZED,
        404: _NOT_FOUND,
        409: _FROZEN,
        413: TOO_LARGE,
        422: _INVALID,
        500: INTERNAL,
        503: _UNAVAILABLE,
    },
)
async def score_similarity_pairs(
    namespace: ExternalKey,
    body: SimilarityPairsRequest,
    request: Request,
    client_app: Annotated[ClientApp, Depends(require_client_app)],
    similarity: Annotated[SimilarityApiOperations, Depends(get_similarity)],
) -> SimilarityPairsResponse:
    result = await similarity.score_pairs(
        client_app.id,
        namespace,
        _to_request(body),
        request_id=_parse_request_id(request),
    )
    return _to_response(result)

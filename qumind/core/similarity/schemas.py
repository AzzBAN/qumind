"""Request and response schemas for ``qumind.core.similarity`` (spec §6.8 block 4, D38)."""

from typing import Final

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "DEFAULT_MAX_PAIRS",
    "SimilarityPair",
    "SimilarityRequest",
    "SimilarityResult",
]

DEFAULT_MAX_PAIRS: Final = 200


class SimilarityRequest(BaseModel):
    """Input to ``SimilarityService.score_pairs``.

    Only static bounds live on the schema so OpenAPI stays deployment-independent (plan B30,
    spec D38); deployment caps (``max_texts``, ``max_text_chars``, ``max_total_chars``, and
    ``max_pairs``) are enforced in ``SimilarityService`` against ``SimilaritySettings``.

    ``min_score`` is required with no server default: cosine scores are not comparable across
    embedding models, so each caller owns its threshold.

    When ``against`` is omitted or ``None``, ``texts`` is compared with itself
    (pairs ``0 <= a < b < len(texts)``). When ``against`` is provided, it must contain at least
    one text (same rules as ``texts``) and pairs are cross-set ``(a, b)`` with ``a`` indexing
    ``texts`` and ``b`` indexing ``against``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    texts: tuple[str, ...] = Field(min_length=1)
    against: tuple[str, ...] | None = Field(default=None, min_length=1)
    min_score: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    max_pairs: int = Field(default=DEFAULT_MAX_PAIRS, ge=1)


class SimilarityPair(BaseModel):
    """One pair of indices whose cosine similarity met ``min_score``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    a: int = Field(ge=0)
    b: int = Field(ge=0)
    score: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)


class SimilarityResult(BaseModel):
    """Pairs meeting ``min_score``, ordered by score descending, then ``a``, then ``b``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    embedding_model: str
    pairs: tuple[SimilarityPair, ...]

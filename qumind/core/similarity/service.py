"""Pairwise cosine similarity over the active embedding model (spec §6.8 block 4, D36, D38).

``SimilarityService.score_pairs`` validates deployment limits before any model call, embeds
input texts through ``core/llm``'s ``embedder`` role (which owns batching via
``QUMIND_MODELS__EMBEDDER__BATCH_SIZE``, per-role concurrency caps, retries, and per-batch
metering through the caller's ``UsageRecorder``), and computes exact cosine similarity.

No database access, no stored text, and no text or vectors are ever logged.
"""

import asyncio
import math
import operator
from collections.abc import Sequence
from typing import Protocol

from qumind.core.config.operations import SimilaritySettings
from qumind.core.llm.schemas import Embeddings
from qumind.core.llm.usage import UsageRecorder
from qumind.core.observability import get_logger
from qumind.core.similarity.errors import (
    MAX_PAIRS_TOO_LARGE_REASON,
    TEXT_TOO_LONG_REASON,
    TOO_MANY_TEXTS_REASON,
    TOTAL_TOO_LARGE_REASON,
    InvalidSimilarityRequest,
)
from qumind.core.similarity.schemas import SimilarityPair, SimilarityRequest, SimilarityResult

__all__ = ["SimilarityService", "TextEmbedder", "cosine_similarity"]

_log = get_logger(__name__)


class TextEmbedder(Protocol):
    """Port satisfied by ``qumind.core.llm.embedder.Embedder``."""

    @property
    def model(self) -> str: ...

    async def embed(self, texts: Sequence[str], *, recorder: UsageRecorder) -> Embeddings: ...


class SimilarityService:
    """Embeds client-supplied texts and returns high-similarity index pairs."""

    def __init__(
        self,
        embedder: TextEmbedder,
        settings: SimilaritySettings | None = None,
    ) -> None:
        self._embedder = embedder
        self._settings = settings or SimilaritySettings()

    async def score_pairs(
        self, request: SimilarityRequest, *, recorder: UsageRecorder
    ) -> SimilarityResult:
        """Score pairs meeting ``request.min_score`` in deterministic descending order.

        Limits are validated before any model call. When ``against`` is ``None`` and ``texts``
        has a single element, no ``a < b`` pair exists so no embedding call is made.
        """
        self._validate(request)

        if request.against is None and len(request.texts) < 2:
            embedding_model = self._embedder.model
            _log.info(
                "similarity_pairs_scored",
                embedding_model=embedding_model,
                text_count=len(request.texts),
                against_count=0,
                pair_count=0,
            )
            return SimilarityResult(embedding_model=embedding_model, pairs=())

        if request.against is None:
            embeddings = await self._embedder.embed(request.texts, recorder=recorder)
            split: int | None = None
            against_count = 0
        else:
            all_texts = (*request.texts, *request.against)
            embeddings = await self._embedder.embed(all_texts, recorder=recorder)
            split = len(request.texts)
            against_count = len(request.against)

        top_pairs = await asyncio.to_thread(
            _score_embeddings,
            embeddings.vectors,
            split=split,
            min_score=request.min_score,
            max_pairs=request.max_pairs,
        )
        _log.info(
            "similarity_pairs_scored",
            embedding_model=embeddings.model,
            text_count=len(request.texts),
            against_count=against_count,
            pair_count=len(top_pairs),
        )
        return SimilarityResult(embedding_model=embeddings.model, pairs=top_pairs)

    def _validate(self, request: SimilarityRequest) -> None:
        self._validate_text_list(request.texts, field="texts")
        if request.against is not None:
            self._validate_text_list(request.against, field="against")
        if request.max_pairs > self._settings.max_pairs:
            raise InvalidSimilarityRequest(
                MAX_PAIRS_TOO_LARGE_REASON,
                data={"requested": request.max_pairs, "max_pairs": self._settings.max_pairs},
            )

    def _validate_text_list(self, items: tuple[str, ...], *, field: str) -> None:
        if len(items) > self._settings.max_texts:
            raise InvalidSimilarityRequest(
                TOO_MANY_TEXTS_REASON,
                data={
                    "field": field,
                    "count": len(items),
                    "max_texts": self._settings.max_texts,
                },
            )
        total_chars = 0
        for index, text in enumerate(items):
            length = len(text)
            if length > self._settings.max_text_chars:
                raise InvalidSimilarityRequest(
                    TEXT_TOO_LONG_REASON,
                    data={
                        "field": field,
                        "index": index,
                        "length": length,
                        "max_text_chars": self._settings.max_text_chars,
                    },
                )
            total_chars += length
        if total_chars > self._settings.max_total_chars:
            raise InvalidSimilarityRequest(
                TOTAL_TOO_LARGE_REASON,
                data={
                    "field": field,
                    "total_chars": total_chars,
                    "max_total_chars": self._settings.max_total_chars,
                },
            )


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity in ``[-1.0, 1.0]``; zero-norm or non-finite inputs yield ``0.0``."""
    if len(a) != len(b):
        msg = f"vector length mismatch: {len(a)} != {len(b)}"
        raise ValueError(msg)
    return _cosine_from_units(_normalize_vector(a), _normalize_vector(b))


def _score_embeddings(
    vectors: Sequence[Sequence[float]],
    *,
    split: int | None,
    min_score: float,
    max_pairs: int,
) -> tuple[SimilarityPair, ...]:
    if split is None:
        units = [_normalize_vector(vector) for vector in vectors]
        pairs = _within_set_pairs(units, min_score=min_score)
    else:
        left_units = [_normalize_vector(vector) for vector in vectors[:split]]
        right_units = [_normalize_vector(vector) for vector in vectors[split:]]
        pairs = _cross_set_pairs(left_units, right_units, min_score=min_score)
    pairs.sort(key=lambda pair: (-pair.score, pair.a, pair.b))
    return tuple(pairs[:max_pairs])


def _normalize_vector(vector: Sequence[float]) -> tuple[float, ...] | None:
    """Unit vector, or ``None`` when empty, zero-norm, or containing non-finite values."""
    if not vector or not all(math.isfinite(x) for x in vector):
        return None
    norm = math.hypot(*vector)
    if norm == 0.0 or not math.isfinite(norm):
        return None
    return tuple(x / norm for x in vector)


def _cosine_from_units(unit_a: tuple[float, ...] | None, unit_b: tuple[float, ...] | None) -> float:
    if unit_a is None or unit_b is None:
        return 0.0
    if unit_a == unit_b:
        return 1.0
    raw = math.fsum(map(operator.mul, unit_a, unit_b))
    return max(-1.0, min(1.0, raw))


def _within_set_pairs(
    units: Sequence[tuple[float, ...] | None], *, min_score: float
) -> list[SimilarityPair]:
    count = len(units)
    return [
        SimilarityPair(a=a, b=b, score=score)
        for a in range(count)
        for b in range(a + 1, count)
        if (score := _cosine_from_units(units[a], units[b])) >= min_score
    ]


def _cross_set_pairs(
    left: Sequence[tuple[float, ...] | None],
    right: Sequence[tuple[float, ...] | None],
    *,
    min_score: float,
) -> list[SimilarityPair]:
    return [
        SimilarityPair(a=a, b=b, score=score)
        for a, unit_a in enumerate(left)
        for b, unit_b in enumerate(right)
        if (score := _cosine_from_units(unit_a, unit_b)) >= min_score
    ]

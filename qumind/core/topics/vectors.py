"""pgvector binding for topic vectors: size and finiteness guard, literal binding, distance.

Vectors are bound as pgvector text literals cast to ``vector(N)`` in SQL (no client codec),
like ``ChunkRepo`` does for chunks.
"""

import math
from collections.abc import Sequence
from typing import Any, Final

from sqlalchemy import ColumnElement, Float, SQLColumnExpression, Text, cast, literal

from qumind.core.documents.models import EMBEDDING_DIMENSIONS, Vector
from qumind.core.llm.errors import DimensionSource, EmbeddingDimensionMismatch
from qumind.core.topics.errors import NonFiniteTopicEmbedding

COSINE_DISTANCE: Final = "<=>"


def cosine_distance(
    left: SQLColumnExpression[Any], right: SQLColumnExpression[Any]
) -> ColumnElement[float]:
    return left.op(COSINE_DISTANCE, return_type=Float())(right)


def require_storable(embedding: Sequence[float]) -> None:
    """Reject a vector that does not fit ``topic.embedding`` before any write."""
    if len(embedding) != EMBEDDING_DIMENSIONS:
        raise EmbeddingDimensionMismatch(
            expected=EMBEDDING_DIMENSIONS, actual=len(embedding), source=DimensionSource.DATABASE
        )
    if not all(math.isfinite(x) for x in embedding):
        raise NonFiniteTopicEmbedding


def vector_param(embedding: Sequence[float]) -> ColumnElement[Any]:
    """``CAST(:p AS vector(N))`` from the pgvector text form ``[x1,x2,...]`` (finite only)."""
    literal_text = "[" + ",".join(repr(float(x)) for x in embedding) + "]"
    return cast(literal(literal_text, Text()), Vector(EMBEDDING_DIMENSIONS))

"""Pairwise embedding similarity (spec §6.8 block 4, D36, D38).

Embeds client-supplied texts through ``core/llm``'s ``embedder`` role and returns pairs whose
cosine similarity meets ``min_score``. Above ``retrieval``, below ``jobs`` (plan B24). Reads
and stores no database rows, and never logs input text.
"""

from qumind.core.similarity.errors import (
    MAX_PAIRS_TOO_LARGE_REASON as MAX_PAIRS_TOO_LARGE_REASON,
)
from qumind.core.similarity.errors import (
    TEXT_TOO_LONG_REASON as TEXT_TOO_LONG_REASON,
)
from qumind.core.similarity.errors import (
    TOO_MANY_TEXTS_REASON as TOO_MANY_TEXTS_REASON,
)
from qumind.core.similarity.errors import (
    TOTAL_TOO_LARGE_REASON as TOTAL_TOO_LARGE_REASON,
)
from qumind.core.similarity.errors import (
    InvalidSimilarityRequest as InvalidSimilarityRequest,
)
from qumind.core.similarity.schemas import (
    DEFAULT_MAX_PAIRS as DEFAULT_MAX_PAIRS,
)
from qumind.core.similarity.schemas import (
    SimilarityPair as SimilarityPair,
)
from qumind.core.similarity.schemas import (
    SimilarityRequest as SimilarityRequest,
)
from qumind.core.similarity.schemas import (
    SimilarityResult as SimilarityResult,
)
from qumind.core.similarity.service import (
    SimilarityService as SimilarityService,
)
from qumind.core.similarity.service import (
    TextEmbedder as TextEmbedder,
)
from qumind.core.similarity.service import (
    cosine_similarity as cosine_similarity,
)

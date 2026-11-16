"""The embedder role with a vector-size guard (plan B3, B27).

``Embedder`` wraps ``ModelGateway.embed``, so batching, the role's concurrency cap, retries,
and per-attempt metering all stay in the gateway. It adds one rule: every vector it returns
has exactly the configured ``QUMIND_EMBEDDING_DIMENSIONS``. A mismatch raises
``EmbeddingDimensionMismatch`` on the first call, before anything is stored.

``verify_dimensions`` is the startup check: it compares the configured size with the
``chunk.embedding`` column (read by the caller, since ``core/llm`` does not touch the
database) and then probes the model once. Every process that embeds (the indexing worker,
later the API for similarity queries) must call it at startup, before serving.
"""

from collections.abc import Sequence
from typing import Final, Self

from qumind.core.config import ModelRole, Settings
from qumind.core.llm.errors import DimensionSource, EmbeddingDimensionMismatch
from qumind.core.llm.gateway import ModelGateway
from qumind.core.llm.schemas import Embeddings
from qumind.core.llm.usage import UsageRecorder

__all__ = ["PROBE_TEXT", "DimensionSource", "Embedder"]

# Fixed, content-free probe text: the startup check needs one vector, not meaning.
PROBE_TEXT: Final = "qumind embedding dimension probe"


class Embedder:
    """Embeds texts with the ``embedder`` role and guarantees the configured vector size."""

    def __init__(self, gateway: ModelGateway, *, dimensions: int) -> None:
        """Raises ``ModelRoleNotConfigured`` when the embedder role is missing from config."""
        if dimensions < 1:
            msg = f"dimensions must be positive, got {dimensions}"
            raise ValueError(msg)
        self._gateway = gateway
        self._dimensions = dimensions
        self._model = gateway.role_settings(ModelRole.EMBEDDER).model

    @classmethod
    def from_settings(cls, gateway: ModelGateway, settings: Settings) -> Self:
        return cls(gateway, dimensions=settings.embedding_dimensions)

    @property
    def model(self) -> str:
        """The configured embedding model name, stored as ``chunk.embedding_model``."""
        return self._model

    @property
    def dimensions(self) -> int:
        return self._dimensions

    async def embed(self, texts: Sequence[str], *, recorder: UsageRecorder) -> Embeddings:
        """Vectors in input order. Every attempt is metered through ``recorder``."""
        result = await self._gateway.embed(texts, recorder=recorder)
        actual = result.dimensions
        if actual is not None and actual != self._dimensions:
            raise EmbeddingDimensionMismatch(
                expected=self._dimensions, actual=actual, source=DimensionSource.MODEL
            )
        return result

    async def verify_dimensions(
        self, *, column_dimensions: int | None, recorder: UsageRecorder
    ) -> None:
        """Startup check (B3): config == database column == model output, else fail fast.

        The column is checked first, so a schema mismatch fails without a model call. The
        probe is one metered call; pass the process's startup recorder.
        """
        if column_dimensions != self._dimensions:
            raise EmbeddingDimensionMismatch(
                expected=self._dimensions,
                actual=column_dimensions,
                source=DimensionSource.DATABASE,
            )
        await self.embed((PROBE_TEXT,), recorder=recorder)

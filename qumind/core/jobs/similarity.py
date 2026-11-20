"""The sync similarity use case behind ``POST /v1/namespaces/{ns}/similarity/pairs`` (P2B-09).

Resolves ``client_app -> namespace`` in a short read transaction, rejects frozen namespaces
(``409 namespace_frozen``, O35) and foreign/purging namespaces (``404 namespace_not_found``),
then runs ``SimilarityService.score_pairs`` outside any open database transaction with a
``RequestUsage`` metering recorder (D36).
"""

import uuid
from typing import Protocol

from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.jobs.context import RecorderSource
from qumind.core.llm.usage import UsageRecorder
from qumind.core.metering.schemas import RequestUsage
from qumind.core.similarity.schemas import SimilarityRequest, SimilarityResult
from qumind.core.tenancy.service import NamespaceService, require_active

__all__ = ["SimilarityOperations", "SimilarityScorer"]


class SimilarityScorer(Protocol):
    """Satisfied by ``qumind.core.similarity.service.SimilarityService``."""

    async def score_pairs(
        self, request: SimilarityRequest, *, recorder: UsageRecorder
    ) -> SimilarityResult: ...


class SimilarityOperations:
    """Sync similarity use case: namespace gate + per-request usage metering."""

    def __init__(
        self,
        database: Database,
        similarity: SimilarityScorer,
        metering: RecorderSource,
        namespaces: NamespaceService | None = None,
    ) -> None:
        self._database = database
        self._similarity = similarity
        self._metering = metering
        self._namespaces = namespaces or NamespaceService()

    async def score_pairs(
        self,
        client_app_id: uuid.UUID,
        namespace_key: str,
        request: SimilarityRequest,
        *,
        request_id: uuid.UUID | None = None,
    ) -> SimilarityResult:
        async with self._database.unit_of_work(RlsContext(client_app_id=client_app_id)) as session:
            namespace = await self._namespaces.get_by_external_key(
                session, client_app_id, namespace_key
            )
        require_active(namespace)
        recorder = self._metering.recorder_for(
            RequestUsage(namespace_id=namespace.id, request_id=request_id or uuid.uuid4())
        )
        return await self._similarity.score_pairs(request, recorder=recorder)

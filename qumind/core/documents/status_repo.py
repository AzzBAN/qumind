"""Read-only aggregates behind the collection status view (plan P1-34).

All counting happens in SQL. Every query filters ``namespace_id`` explicitly (RLS is the second
layer). "Served" chunks are those of each document's ``indexed_content_hash`` version, the same
rule retrieval uses (spec §6.3), so superseded or half-built versions never count.
"""

import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Final

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import aggregate_order_by
from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.documents.models import Chunk, Document, DocumentStatus

__all__ = ["CollectionStatusRepo", "FailedDocument", "ServedChunkStats"]

UNKNOWN_ERROR_CODE: Final = "unknown"
UNKNOWN_ERROR_MESSAGE: Final = "Indexing failed"


@dataclass(frozen=True, slots=True)
class ServedChunkStats:
    chunk_count: int
    embedding_model: str | None  # model of the newest served chunk; None when nothing is served
    last_indexed_at: datetime | None  # when the newest served chunk was written


@dataclass(frozen=True, slots=True)
class FailedDocument:
    document_key: str
    code: str
    message: str


class CollectionStatusRepo:
    async def served_chunk_stats(
        self, session: AsyncSession, namespace_id: uuid.UUID, collection_id: uuid.UUID
    ) -> ServedChunkStats:
        stmt = (
            select(
                func.count(Chunk.id),
                func.max(Chunk.created_at),
                func.array_agg(aggregate_order_by(Chunk.embedding_model, Chunk.created_at.desc())),
            )
            .join(
                Document,
                (Document.namespace_id == Chunk.namespace_id)
                & (Document.id == Chunk.document_id)
                & (Document.indexed_content_hash == Chunk.content_hash),
            )
            .where(Chunk.namespace_id == namespace_id, Chunk.collection_id == collection_id)
        )
        count, last_at, models = (await session.execute(stmt)).one()
        return ServedChunkStats(
            chunk_count=count,
            embedding_model=models[0] if models else None,
            last_indexed_at=last_at,
        )

    async def list_failed(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        collection_id: uuid.UUID,
        *,
        limit: int,
    ) -> list[FailedDocument]:
        """Up to ``limit`` failed documents by key, with the recorded ``index_error`` code and
        message only (never its ``data``)."""
        stmt = (
            select(
                Document.external_key,
                Document.index_error["code"].astext,
                Document.index_error["message"].astext,
            )
            .where(
                Document.namespace_id == namespace_id,
                Document.collection_id == collection_id,
                Document.status == DocumentStatus.FAILED.value,
            )
            .order_by(Document.external_key)
            .limit(limit)
        )
        return [
            FailedDocument(key, code or UNKNOWN_ERROR_CODE, message or UNKNOWN_ERROR_MESSAGE)
            for key, code, message in await session.execute(stmt)
        ]

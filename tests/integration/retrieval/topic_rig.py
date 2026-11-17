"""Topics with explicit link weights for coverage tests (real rows, no extraction)."""

import uuid
from collections.abc import Mapping

from sqlalchemy.dialects.postgresql import insert as pg_insert

from qumind.core.db.session import Database
from qumind.core.documents.models import EMBEDDING_DIMENSIONS
from qumind.core.topics.models import TopicChunk
from qumind.core.topics.repo import TopicRepo
from tests.integration.retrieval.rig import EMBEDDER, MODEL, ctx

TOPICS = TopicRepo()


async def make_topic(
    app_db: Database,
    namespace_id: uuid.UUID,
    collection_id: uuid.UUID,
    label: str,
    weights: Mapping[uuid.UUID, float],
    *,
    model: str = MODEL,
) -> uuid.UUID:
    """A live topic (``document_count`` refreshed) linked to chunks at the given weights."""
    async with app_db.unit_of_work(ctx(namespace_id)) as session:
        topic_id = await TOPICS.insert(
            session,
            namespace_id,
            collection_id=collection_id,
            label=label,
            description=label,
            embedding=EMBEDDER.embed(label)[:EMBEDDING_DIMENSIONS],
            embedding_model=model,
        )
        for chunk_id, weight in weights.items():
            await session.execute(
                pg_insert(TopicChunk).values(
                    topic_id=topic_id, chunk_id=chunk_id, namespace_id=namespace_id, weight=weight
                )
            )
        await TOPICS.refresh_document_counts(session, namespace_id, [topic_id])
    return topic_id


async def alias(
    app_db: Database, namespace_id: uuid.UUID, old_topic_id: uuid.UUID, canonical: uuid.UUID
) -> None:
    async with app_db.unit_of_work(ctx(namespace_id)) as session:
        await TOPICS.insert_alias(
            session, namespace_id, old_topic_id=old_topic_id, canonical_topic_id=canonical
        )

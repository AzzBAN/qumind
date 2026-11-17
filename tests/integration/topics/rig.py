"""Shared setup for topic merge integration tests: documents with real chunks and candidates.

Chunk and topic vectors come from the deterministic hash embedder, so "same concept" means
shared words and stems (Indonesian and English fixtures both work).
"""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import text

from qumind.core.config import TopicSettings
from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.documents.models import EMBEDDING_DIMENSIONS
from qumind.core.documents.repo import ChunkRepo, CollectionRepo, DocumentRepo
from qumind.core.documents.schemas import NewChunk
from qumind.core.topics.schemas import EmbeddedTopics, TopicCandidate, TopicMergeResult
from qumind.core.topics.service import TopicService, topic_embedding_text
from tests.fakes.embedder import FakeEmbedder

MODEL = "fake-embedder-a"
OTHER_MODEL = "fake-embedder-b"
THRESHOLD = 0.85
EMBEDDER = FakeEmbedder(EMBEDDING_DIMENSIONS)

# Same concept, worded differently: cosine ~0.90 under the hash embedder.
PHOTOSYNTHESIS = ("Fotosintesis", "Proses tumbuhan mengubah energi cahaya menjadi energi kimia.")
PHOTOSYNTHESIS_REWORDED = (
    "Fotosintesis pada tumbuhan",
    "Tumbuhan mengubah energi cahaya menjadi energi kimia.",
)
# Distinct concepts: cosine 0.1 to 0.25 against PHOTOSYNTHESIS.
RESPIRATION = ("Respirasi sel", "Sel memecah glukosa untuk menghasilkan energi.")
DIGESTION = ("Sistem pencernaan", "Organ yang mencerna makanan di dalam tubuh manusia.")
TECTONICS = ("Plate tectonics", "How continental plates move over the mantle.")

CHUNK_TEXTS = (
    "Fotosintesis terjadi di kloroplas. Tumbuhan mengubah energi cahaya menjadi energi kimia.",
    "Respirasi sel memecah glukosa di mitokondria untuk menghasilkan energi.",
    "Lambung dan usus adalah organ sistem pencernaan yang mencerna makanan.",
)

COLLECTIONS = CollectionRepo()
DOCUMENTS = DocumentRepo()
CHUNKS = ChunkRepo()


@dataclass(frozen=True, slots=True)
class Doc:
    namespace_id: uuid.UUID
    collection_id: uuid.UUID
    document_id: uuid.UUID
    chunk_ids: dict[int, uuid.UUID]


def ctx(namespace_id: uuid.UUID) -> RlsContext:
    return RlsContext(namespace_id=namespace_id)


def service(threshold: float = THRESHOLD) -> TopicService:
    return TopicService(TopicSettings(merge_similarity_threshold=threshold))


def candidate(
    concept: tuple[str, str], ordinals: Sequence[int] = (0,), *, vector_text: str | None = None
) -> TopicCandidate:
    label, description = concept
    source = vector_text or topic_embedding_text(label, description)
    return TopicCandidate(
        label=label,
        description=description,
        embedding=tuple(EMBEDDER.embed(source)),
        chunk_ordinals=tuple(ordinals),
    )


def topics(*candidates: TopicCandidate, model: str = MODEL) -> EmbeddedTopics:
    return EmbeddedTopics(embedding_model=model, topics=candidates)


async def make_document(
    app_db: Database,
    namespace_id: uuid.UUID,
    key: str,
    *,
    collection_key: str = "col",
    texts: Sequence[str] = CHUNK_TEXTS,
    model: str = MODEL,
) -> Doc:
    async with app_db.unit_of_work(ctx(namespace_id)) as session:
        collection = await COLLECTIONS.upsert(
            session, namespace_id, collection_key, title=None, metadata=None
        )
        document = await DOCUMENTS.insert_if_absent(
            session,
            namespace_id,
            collection.id,
            key,
            path=[],
            title=None,
            metadata={},
            content_hash="h1",
            source_updated_at=None,
        )
        assert document is not None
        ids = await CHUNKS.insert_version(
            session,
            namespace_id,
            collection_id=collection.id,
            document_id=document.id,
            content_hash="h1",
            embedding_model=model,
            chunks=[
                NewChunk(
                    ordinal=i,
                    text=t,
                    token_count=len(t.split()),
                    heading_trail=(),
                    document_path=(),
                    page_start=None,
                    page_end=None,
                    embedding=tuple(EMBEDDER.embed(t)),
                )
                for i, t in enumerate(texts)
            ],
        )
    return Doc(namespace_id, collection.id, document.id, dict(enumerate(ids)))


async def merge(
    app_db: Database,
    doc: Doc,
    embedded: EmbeddedTopics,
    *,
    topic_service: TopicService | None = None,
) -> TopicMergeResult:
    async with app_db.unit_of_work(ctx(doc.namespace_id)) as session:
        return await (topic_service or service()).merge_document_topics(
            session,
            doc.namespace_id,
            collection_id=doc.collection_id,
            document_id=doc.document_id,
            topics=embedded,
            chunk_ids=doc.chunk_ids,
        )


async def topic_rows(
    app_db: Database, namespace_id: uuid.UUID
) -> list[tuple[uuid.UUID, str, int, str]]:
    """``(id, label, document_count, embedding_model)`` per topic, oldest first."""
    async with app_db.unit_of_work(ctx(namespace_id)) as session:
        rows = await session.execute(
            text(
                "SELECT id, label, document_count, embedding_model FROM topic "
                "ORDER BY created_at, id"
            )
        )
        return [(r[0], r[1], r[2], r[3]) for r in rows]


async def links(
    app_db: Database, namespace_id: uuid.UUID, topic_id: uuid.UUID
) -> dict[uuid.UUID, float]:
    async with app_db.unit_of_work(ctx(namespace_id)) as session:
        rows = await session.execute(
            text("SELECT chunk_id, weight FROM topic_chunk WHERE topic_id = :t"), {"t": topic_id}
        )
        return {r[0]: r[1] for r in rows}


async def aliases(app_db: Database, namespace_id: uuid.UUID) -> dict[uuid.UUID, uuid.UUID]:
    async with app_db.unit_of_work(ctx(namespace_id)) as session:
        rows = await session.execute(
            text("SELECT old_topic_id, canonical_topic_id FROM topic_alias")
        )
        return {r[0]: r[1] for r in rows}

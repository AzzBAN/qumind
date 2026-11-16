"""IndexingService logic with in-memory stores (no DB, no model server, no mocks)."""

import math
import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, cast

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.config import ChunkingSettings, ModelRole
from qumind.core.db.rls import RlsContext
from qumind.core.documents.errors import NonFiniteEmbedding
from qumind.core.documents.hashing import hash_text
from qumind.core.documents.models import (
    Collection,
    Document,
    DocumentFile,
    DocumentFileStatus,
    DocumentStatus,
)
from qumind.core.documents.schemas import NewChunk
from qumind.core.ingestion.chunker import StructureAwareChunker
from qumind.core.ingestion.service import IndexingService, IndexOutcome
from qumind.core.llm.errors import ModelRequestRejected, ModelUnavailable, StructuredOutputError
from qumind.core.llm.schemas import Embeddings
from qumind.core.llm.usage import UsageRecorder
from qumind.core.metering.schemas import IndexingUsage, UsageSourceRef
from qumind.core.tenancy.errors import NamespacePurging
from qumind.core.topics.errors import NonFiniteTopicEmbedding, TopicExtractionFailed
from qumind.core.topics.schemas import (
    ChunkText,
    EmbeddedTopics,
    ExtractedTopic,
    TopicExtraction,
    TopicMergeResult,
)
from tests.fakes.file_store import FakeFileStore

NS = uuid.uuid4()
SESSION = cast(AsyncSession, object())  # fakes never touch the session
TEXT = "# Judul\n\nIsi dokumen pertama.\n"
HASH = hash_text(TEXT)
DIMS = 4


@dataclass
class World:
    """One in-memory database shared by every fake store."""

    document: Document
    collection: Collection
    source: DocumentFile | None
    chunks: dict[str, list[NewChunk]] = field(default_factory=dict)
    events: list[str] = field(default_factory=list)
    merges: list[dict[str, Any]] = field(default_factory=list)
    open_transactions: int = 0
    purging: bool = False


class FakeDb:
    def __init__(self, world: World) -> None:
        self.world = world

    @asynccontextmanager
    async def unit_of_work(self, context: RlsContext) -> AsyncIterator[AsyncSession]:
        assert context.namespace_id == NS
        self.world.open_transactions += 1
        try:
            yield SESSION
        finally:
            self.world.open_transactions -= 1


class FakeDocuments:
    def __init__(self, world: World) -> None:
        self.w = world

    async def get_by_id(
        self,
        session: AsyncSession,
        ns: uuid.UUID,
        document_id: uuid.UUID,
        *,
        for_update: bool = False,
    ) -> Document | None:
        same = ns == NS and document_id == self.w.document.id
        return self.w.document if same else None

    async def acquire_indexing_lock(
        self, session: AsyncSession, ns: uuid.UUID, doc: uuid.UUID
    ) -> None:
        self.w.events.append("lock")

    async def mark_indexed(
        self, session: AsyncSession, ns: uuid.UUID, doc: uuid.UUID, *, content_hash: str
    ) -> bool:
        self.w.document.indexed_content_hash = content_hash
        self.w.document.status = DocumentStatus.INDEXED.value
        self.w.document.index_error = None
        return True

    async def mark_failed(
        self,
        session: AsyncSession,
        ns: uuid.UUID,
        doc: uuid.UUID,
        *,
        content_hash: str,
        index_error: dict[str, Any],
    ) -> bool:
        self.w.document.status = DocumentStatus.FAILED.value
        self.w.document.index_error = index_error
        return True


class FakeCollections:
    def __init__(self, world: World) -> None:
        self.w = world

    async def get_by_id(
        self, session: AsyncSession, ns: uuid.UUID, cid: uuid.UUID
    ) -> Collection | None:
        return self.w.collection


class FakeFiles:
    def __init__(self, world: World) -> None:
        self.w = world

    async def get_current(
        self, session: AsyncSession, ns: uuid.UUID, doc: uuid.UUID
    ) -> DocumentFile | None:
        return self.w.source


class FakeChunks:
    def __init__(self, world: World) -> None:
        self.w = world

    async def insert_version(
        self,
        session: AsyncSession,
        ns: uuid.UUID,
        *,
        collection_id: uuid.UUID,
        document_id: uuid.UUID,
        content_hash: str,
        embedding_model: str,
        chunks: Sequence[NewChunk],
    ) -> list[uuid.UUID]:
        assert embedding_model == "fake-model"
        for chunk in chunks:  # the real repo rejects these before writing anything
            if not all(math.isfinite(x) for x in chunk.embedding):
                raise NonFiniteEmbedding(ordinal=chunk.ordinal)
        self.w.chunks[content_hash] = list(chunks)
        self.w.events.append("insert_chunks")
        return [uuid.uuid4() for _ in chunks]

    async def delete_version(
        self, session: AsyncSession, ns: uuid.UUID, doc: uuid.UUID, content_hash: str
    ) -> int:
        return len(self.w.chunks.pop(content_hash, []))

    async def delete_other_versions(
        self, session: AsyncSession, ns: uuid.UUID, doc: uuid.UUID, *, keep_content_hash: str
    ) -> int:
        self.w.events.append("delete_other_versions")
        stale = [h for h in self.w.chunks if h != keep_content_hash]
        return sum(len(self.w.chunks.pop(h)) for h in stale)


class FakeTopicExtractor:
    """Answers with three topics citing the first, second, and last chunk."""

    def __init__(self, world: World, *, fail_with: Exception | None = None) -> None:
        self.w = world
        self.fail_with = fail_with
        self.seen: list[tuple[ChunkText, ...]] = []

    async def extract(
        self, chunks: Sequence[ChunkText], *, recorder: UsageRecorder
    ) -> TopicExtraction:
        assert self.w.open_transactions == 0, "model call with a transaction open"
        if self.fail_with is not None:
            raise self.fail_with
        self.seen.append(tuple(chunks))
        ordinals = [chunks[0].ordinal, chunks[len(chunks) // 2].ordinal, chunks[-1].ordinal]
        return TopicExtraction(
            topics=tuple(
                ExtractedTopic(label=f"T{i}", description=f"D{i}", chunk_ordinals=(o,))
                for i, o in enumerate(ordinals)
            ),
            prompt_ref="extract_topics.v1",
            window_count=1,
        )


class FakeTopics:
    """Records what the swap hands to the topic merge."""

    def __init__(self, world: World, *, fail_with: Exception | None = None) -> None:
        self.w = world
        self.fail_with = fail_with

    async def merge_document_topics(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        *,
        collection_id: uuid.UUID,
        document_id: uuid.UUID,
        topics: EmbeddedTopics,
        chunk_ids: Mapping[int, uuid.UUID],
    ) -> TopicMergeResult:
        assert self.w.open_transactions == 1, "merge must run inside the swap transaction"
        self.w.events.append("merge_topics")
        if self.fail_with is not None:
            raise self.fail_with
        self.w.merges.append(
            {"collection_id": collection_id, "topics": topics, "chunk_ids": dict(chunk_ids)}
        )
        return TopicMergeResult(
            topic_ids=tuple(uuid.uuid4() for _ in topics.topics),
            created_count=len(topics.topics),
            linked_count=0,
            folded_count=0,
        )


class FakeRecorders:
    def __init__(self) -> None:
        self.sources: list[UsageSourceRef] = []

    def recorder_for(self, source: UsageSourceRef) -> UsageRecorder:
        self.sources.append(source)
        return cast(UsageRecorder, object())


@dataclass
class FakeEmbedder:
    world: World
    calls: int = 0
    fail_with: Exception | None = None
    nan_vectors: bool = False

    async def embed(self, texts: Sequence[str], *, recorder: UsageRecorder) -> Embeddings:
        assert self.world.open_transactions == 0, "model call with a transaction open"
        self.calls += 1
        if self.fail_with is not None:
            raise self.fail_with
        first = math.nan if self.nan_vectors else 1.0
        return Embeddings(
            model="fake-model", vectors=tuple((first, *((1.0,) * (DIMS - 1))) for _ in texts)
        )


class Rig:
    def __init__(
        self,
        *,
        max_chunks: int = 10,
        source_text: str | None = TEXT,
        nan_vectors: bool = False,
        embed_error: Exception | None = None,
        extract_error: Exception | None = None,
        merge_error: Exception | None = None,
    ) -> None:
        collection = Collection(id=uuid.uuid4(), namespace_id=NS, external_key="handbook")
        document = Document(
            id=uuid.uuid4(),
            namespace_id=NS,
            collection_id=collection.id,
            external_key="intro",
            path=[{"key": "bab-1"}],
            content_hash=HASH,
            indexed_content_hash=None,
            status=DocumentStatus.PENDING.value,
        )
        source = DocumentFile(
            id=uuid.uuid4(),
            namespace_id=NS,
            document_id=document.id,
            origin="inline",
            storage_key="k/1",
            mime_type="text/markdown",
            size_bytes=1,
            content_hash=HASH,
            status=DocumentFileStatus.STORED.value,
        )
        self.world = World(document, collection, source)
        self.store = FakeFileStore()
        if source_text is not None:
            self.store.objects["k/1"] = source_text.encode()
        self.embedder = FakeEmbedder(self.world, nan_vectors=nan_vectors, fail_with=embed_error)
        self.recorders = FakeRecorders()
        self.extractor = FakeTopicExtractor(self.world, fail_with=extract_error)
        self.service = IndexingService(
            db=FakeDb(self.world),
            file_store=self.store,
            embedder=self.embedder,
            chunker=StructureAwareChunker(ChunkingSettings(), max_chunks=max_chunks),
            recorders=self.recorders,
            topic_extractor=self.extractor,
            topics=FakeTopics(self.world, fail_with=merge_error),
            documents=FakeDocuments(self.world),
            collections=FakeCollections(self.world),
            files=FakeFiles(self.world),
            chunks=FakeChunks(self.world),
            fence=self._fence,
        )

    async def _fence(self, session: AsyncSession, namespace_id: uuid.UUID) -> None:
        self.world.events.append("fence")
        if self.world.purging:
            raise NamespacePurging

    async def run(self, expected: str = HASH) -> IndexOutcome:
        return (await self.service.index_document(NS, self.world.document.id, expected)).outcome


async def test_index_stores_chunks_with_document_path_and_meters_by_keys() -> None:
    rig = Rig()

    outcome = await rig.run()

    chunks = rig.world.chunks[HASH]
    assert outcome is IndexOutcome.INDEXED
    assert chunks[0].document_path == ("bab-1",)
    assert rig.world.document.indexed_content_hash == HASH
    assert rig.recorders.sources == [IndexingUsage(NS, rig.world.document.id, "intro", "handbook")]


async def test_every_transaction_takes_the_fence_before_the_document_lock() -> None:
    rig = Rig()

    await rig.run()

    guards = [e for e in rig.world.events if e in {"fence", "lock"}]
    assert guards == ["fence", "lock", "fence", "lock"]


async def test_already_indexed_hash_does_not_read_the_file_or_embed() -> None:
    rig = Rig()
    rig.world.document.indexed_content_hash = HASH
    rig.world.document.status = DocumentStatus.INDEXED.value
    rig.store.objects.clear()

    outcome = await rig.run()

    assert outcome is IndexOutcome.ALREADY_INDEXED
    assert rig.embedder.calls == 0


async def test_hash_that_is_not_the_latest_content_is_stale() -> None:
    rig = Rig()

    outcome = await rig.run(hash_text("older"))

    assert outcome is IndexOutcome.STALE
    assert rig.embedder.calls == 0


async def test_document_in_another_namespace_is_missing() -> None:
    rig = Rig()

    result = await rig.service.index_document(NS, uuid.uuid4(), HASH)

    assert result.outcome is IndexOutcome.MISSING


@pytest.mark.parametrize(
    ("kwargs", "code"),
    [
        ({"source_text": None}, "source_unavailable"),
        ({"source_text": "   \n"}, "no_extractable_text"),
        ({"max_chunks": 1, "source_text": "# A\n\nx\n\n# B\n\ny\n"}, "too_many_chunks"),
        ({"nan_vectors": True}, "embedding_not_finite"),
        ({"embed_error": ModelUnavailable(ModelRole.EMBEDDER, attempts=3)}, "model_unavailable"),
        (
            {"extract_error": TopicExtractionFailed(reason="too_few_topics")},
            "topic_extraction_failed",
        ),
        (
            {"extract_error": StructuredOutputError(ModelRole.TOPIC_EXTRACTOR, attempts=3)},
            "structured_output_invalid",
        ),
        ({"merge_error": NonFiniteTopicEmbedding()}, "embedding_not_finite"),
        (
            {"embed_error": ModelRequestRejected(ModelRole.EMBEDDER, status_code=422)},
            "model_request_rejected",
        ),
    ],
)
async def test_failures_record_a_client_safe_error_and_leave_no_chunks(
    kwargs: dict[str, Any], code: str
) -> None:
    rig = Rig(**kwargs)
    if "source_text" in kwargs and kwargs["source_text"] is not None:
        rig.world.document.content_hash = hash_text(kwargs["source_text"])
        rig.world.source.content_hash = hash_text(kwargs["source_text"])  # type: ignore[union-attr]  # set above
    expected = rig.world.document.content_hash
    assert expected is not None

    result = await rig.service.index_document(NS, rig.world.document.id, expected)

    document = rig.world.document
    assert (result.outcome, result.error_code) == (IndexOutcome.FAILED, code)
    assert document.status == "failed"
    assert document.index_error is not None
    assert document.index_error["code"] == code
    assert "Judul" not in str(document.index_error)
    assert rig.world.chunks == {}


async def test_purging_namespace_aborts_before_any_read_or_embed() -> None:
    rig = Rig()
    rig.world.purging = True

    with pytest.raises(NamespacePurging):
        await rig.run()

    assert rig.embedder.calls == 0
    assert rig.world.chunks == {}


async def test_model_unavailable_propagates_on_non_final_attempt_and_leaves_document_pending() -> (
    None
):
    error = ModelUnavailable(ModelRole.EMBEDDER, attempts=3)
    rig = Rig(embed_error=error)

    with pytest.raises(ModelUnavailable):
        await rig.service.index_document(NS, rig.world.document.id, HASH, is_final_attempt=False)

    document = rig.world.document
    assert (document.status, document.index_error) == ("pending", None)
    assert rig.world.chunks == {}


async def test_model_unavailable_parks_document_failed_on_final_attempt() -> None:
    rig = Rig(embed_error=ModelUnavailable(ModelRole.EMBEDDER, attempts=3))

    result = await rig.service.index_document(NS, rig.world.document.id, HASH)

    assert (result.outcome, result.error_code) == (IndexOutcome.FAILED, "model_unavailable")
    assert rig.world.document.status == "failed"


@pytest.mark.parametrize("status_code", [400, 413, 422])
async def test_content_rejection_by_model_server_parks_document(status_code: int) -> None:
    rig = Rig(embed_error=ModelRequestRejected(ModelRole.EMBEDDER, status_code=status_code))

    result = await rig.service.index_document(NS, rig.world.document.id, HASH)

    assert (result.outcome, result.error_code) == (IndexOutcome.FAILED, "model_request_rejected")
    assert rig.world.document.status == "failed"


@pytest.mark.parametrize("status_code", [401, 403, 404, 418])
async def test_deployment_rejection_by_model_server_propagates(status_code: int) -> None:
    rig = Rig(embed_error=ModelRequestRejected(ModelRole.EMBEDDER, status_code=status_code))

    with pytest.raises(ModelRequestRejected):
        await rig.service.index_document(NS, rig.world.document.id, HASH)

    document = rig.world.document
    assert (document.status, document.index_error) == ("pending", None)


async def test_parallel_winner_makes_failing_loser_report_already_indexed() -> None:
    rig = Rig(embed_error=ModelUnavailable(ModelRole.EMBEDDER, attempts=3))
    document = rig.world.document
    original = rig.embedder.embed

    async def winner_indexes_first(texts: Sequence[str], *, recorder: UsageRecorder) -> Embeddings:
        document.indexed_content_hash = HASH
        document.status = DocumentStatus.INDEXED.value
        return await original(texts, recorder=recorder)

    rig.embedder.embed = winner_indexes_first  # type: ignore[method-assign]  # test seam

    result = await rig.service.index_document(NS, document.id, HASH)

    assert result.outcome is IndexOutcome.ALREADY_INDEXED
    assert (document.status, document.index_error) == ("indexed", None)


async def test_swap_merges_topics_with_chunk_ids_by_ordinal_before_deleting_old_versions() -> None:
    rig = Rig()

    await rig.run()

    [merge] = rig.world.merges
    stored = rig.world.chunks[HASH]
    assert sorted(merge["chunk_ids"]) == [chunk.ordinal for chunk in stored]
    assert merge["collection_id"] == rig.world.collection.id
    assert [t.label for t in merge["topics"].topics] == ["T0", "T1", "T2"]
    assert merge["topics"].embedding_model == "fake-model"
    events = rig.world.events
    assert events.index("insert_chunks") < events.index("merge_topics")
    assert events.index("merge_topics") < events.index("delete_other_versions")


async def test_topic_extractor_sees_every_chunk_in_order() -> None:
    rig = Rig()

    await rig.run()

    [seen] = rig.extractor.seen
    assert [c.ordinal for c in seen] == [c.ordinal for c in rig.world.chunks[HASH]]


async def test_topic_failure_leaves_no_merge_and_marks_document_failed() -> None:
    rig = Rig(extract_error=TopicExtractionFailed(reason="too_few_topics"))

    result = await rig.run()

    assert result is IndexOutcome.FAILED
    assert rig.world.merges == []
    assert rig.world.chunks == {}
    assert rig.world.document.index_error == {
        "code": "topic_extraction_failed",
        "message": "Topics could not be extracted from the document",
        "data": {"reason": "too_few_topics"},
    }

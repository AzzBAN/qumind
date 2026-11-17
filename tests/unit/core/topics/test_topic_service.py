"""Topic merge helpers that need no database (plan P1-33); the SQL paths are integration-tested."""

import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import pytest

from qumind.core.config import TopicSettings
from qumind.core.llm.schemas import Embeddings
from qumind.core.llm.usage import UsageRecorder
from qumind.core.topics.schemas import EmbeddedTopics, ExtractedTopic, TopicCandidate, TopicMatch
from qumind.core.topics.service import (
    TopicService,
    choose_survivor,
    embed_topics,
    topic_embedding_text,
)
from tests.fakes.embedder import FakeEmbedder
from tests.unit.core.llm.conftest import RecordingRecorder

MODEL = "fake-embedder"
EPOCH = datetime(2026, 11, 16, tzinfo=UTC)


class StubEmbedder:
    """Records the texts it was asked to embed and answers with the fake hash embedder."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []
        self._fake = FakeEmbedder()

    async def embed(self, texts: Sequence[str], *, recorder: UsageRecorder) -> Embeddings:
        self.calls.append(tuple(texts))
        return Embeddings(model=MODEL, vectors=tuple(tuple(self._fake.embed(t)) for t in texts))


def extracted(label: str, ordinals: tuple[int, ...] = (0,)) -> ExtractedTopic:
    return ExtractedTopic(label=label, description=f"Tentang {label}.", chunk_ordinals=ordinals)


def match(
    *, distance: float = 0.1, document_count: int = 1, age_s: int = 0, topic_id: int = 1
) -> TopicMatch:
    return TopicMatch(
        topic_id=uuid.UUID(int=topic_id),
        distance=distance,
        document_count=document_count,
        created_at=EPOCH - timedelta(seconds=age_s),
    )


def test_topic_embedding_text_joins_label_and_description() -> None:
    text = topic_embedding_text("Fotosintesis", "Tumbuhan mengubah cahaya.")

    assert text == "Fotosintesis\nTumbuhan mengubah cahaya."


async def test_embed_topics_embeds_every_topic_in_one_call_in_order() -> None:
    embedder = StubEmbedder()
    topics = [extracted("Fotosintesis", (0, 2)), extracted("Respirasi sel", (1,))]

    result = await embed_topics(topics, embedder, recorder=RecordingRecorder())

    assert embedder.calls == [
        (
            topic_embedding_text("Fotosintesis", "Tentang Fotosintesis."),
            topic_embedding_text("Respirasi sel", "Tentang Respirasi sel."),
        )
    ]
    assert result.embedding_model == MODEL
    assert [(c.label, c.chunk_ordinals) for c in result.topics] == [
        ("Fotosintesis", (0, 2)),
        ("Respirasi sel", (1,)),
    ]
    assert result.topics[0].embedding == tuple(
        FakeEmbedder().embed(topic_embedding_text("Fotosintesis", "Tentang Fotosintesis."))
    )


async def test_embed_topics_with_no_topics_makes_no_model_call() -> None:
    embedder = StubEmbedder()

    result = await embed_topics([], embedder, recorder=RecordingRecorder())

    assert (embedder.calls, result.topics) == ([], ())


@pytest.mark.parametrize(
    ("matches", "expected"),
    [
        ([match(topic_id=1)], 1),
        ([match(topic_id=1, document_count=1), match(topic_id=2, document_count=3)], 2),
        ([match(topic_id=1, age_s=0), match(topic_id=2, age_s=60)], 2),
        ([match(topic_id=2), match(topic_id=1)], 1),
    ],
    ids=["single", "most_documents", "oldest_on_tie", "lowest_id_on_full_tie"],
)
def test_choose_survivor_prefers_established_topics(
    matches: list[TopicMatch], expected: int
) -> None:
    assert choose_survivor(matches) == uuid.UUID(int=expected)


def test_choose_survivor_rejects_empty_matches() -> None:
    with pytest.raises(ValueError, match="no matches"):
        choose_survivor([])


async def test_merge_rejects_ordinals_without_a_chunk_id_before_any_query() -> None:
    service = TopicService(TopicSettings())
    candidate = TopicCandidate(
        label="Fotosintesis", description="d", embedding=(1.0,), chunk_ordinals=(0, 7)
    )

    with pytest.raises(ValueError, match="chunk ordinals"):
        await service.merge_document_topics(
            session=None,  # type: ignore[arg-type]  # never reached: validation comes first
            namespace_id=uuid.uuid4(),
            collection_id=uuid.uuid4(),
            document_id=uuid.uuid4(),
            topics=EmbeddedTopics(embedding_model=MODEL, topics=(candidate,)),
            chunk_ids={0: uuid.uuid4()},
        )

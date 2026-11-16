"""The scripted topic-extractor responder is deterministic and cites every source."""

import json

import pytest

from tests.fakes.responders import ChatRequest, ResponseMode, SourceBlock
from tests.fakes.topic_extractor import TopicExtractorResponder


def request_with(*source_ids: str) -> ChatRequest:
    return ChatRequest(
        model="fake-topic-extractor",
        messages=(),
        mode=ResponseMode.JSON_SCHEMA,
        schema=None,
        sources=tuple(SourceBlock(id=i, text=f"text {i}") for i in source_ids),
    )


def test_responder_cites_every_source_exactly_once() -> None:
    reply = json.loads(TopicExtractorResponder(topic_count=3)(request_with("0", "1", "2", "3")))

    cited = sorted(o for topic in reply["topics"] for o in topic["chunk_ordinals"])
    assert cited == [0, 1, 2, 3]
    assert [t["label"] for t in reply["topics"]] == ["Topic A", "Topic B", "Topic C"]


def test_responder_cites_the_first_source_when_there_are_fewer_sources_than_topics() -> None:
    reply = json.loads(TopicExtractorResponder(topic_count=3)(request_with("7")))

    assert [t["chunk_ordinals"] for t in reply["topics"]] == [[7], [7], [7]]


def test_responder_rejects_an_unsupported_topic_count() -> None:
    with pytest.raises(ValueError, match="topic_count"):
        TopicExtractorResponder(topic_count=0)

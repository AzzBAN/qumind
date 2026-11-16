"""Scripted responder for the ``topic_extractor`` role (plan P1-32).

``TopicExtractorResponder`` reads the numbered ``<source id="N">`` blocks of an extraction
prompt and answers with ``topic_count`` topics named ``<prefix> A``, ``<prefix> B``, ...
Topic ``i`` cites every ``topic_count``-th source starting at ``i``, so replies are
deterministic, every source is cited by some topic, and two windows of one document produce
the same labels (which is what the in-document merge has to fold together). Plug it into
``FakeModelServer(chat_models={...})``; use ``FakeModelServer.script`` for one-off replies.
"""

import json
import string
from dataclasses import dataclass

from tests.fakes.responders import ChatRequest

DEFAULT_TOPIC_COUNT = 3
DEFAULT_LABEL_PREFIX = "Topic"


@dataclass(frozen=True, slots=True)
class TopicExtractorResponder:
    topic_count: int = DEFAULT_TOPIC_COUNT
    label_prefix: str = DEFAULT_LABEL_PREFIX

    def __post_init__(self) -> None:
        if not 1 <= self.topic_count <= len(string.ascii_uppercase):
            msg = f"topic_count must be between 1 and {len(string.ascii_uppercase)}"
            raise ValueError(msg)

    def __call__(self, request: ChatRequest) -> str:
        ordinals = [int(source.id) for source in request.sources]
        topics = []
        for index in range(self.topic_count):
            cited = ordinals[index :: self.topic_count] or ordinals[:1]
            letter = string.ascii_uppercase[index]
            topics.append(
                {
                    "label": f"{self.label_prefix} {letter}",
                    "description": f"Fake description of {self.label_prefix} {letter}.",
                    "chunk_ordinals": cited,
                }
            )
        return json.dumps({"topics": topics})

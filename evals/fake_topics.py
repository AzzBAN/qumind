"""Fake ``topic_extractor`` for ``--models fake``: topics from the gold concepts.

``tests.fakes.topic_extractor.TopicExtractorResponder`` names topics ``Topic A, B, ...``
regardless of content, which makes topic-merge and targeted metrics meaningless. This
responder answers like an ideal extractor instead: for every gold concept whose evidence a
source block contains, one topic that cites exactly those blocks. Its label is one of the
concept's variants, picked per document (a hash of the first source), so the same concept
reaches the collection merge under different wordings, as it would from a real model. The
description is the concept's own, so merging depends on the engine's embedding and threshold.

In fake mode the topic metrics therefore measure the engine's merge and retrieval logic, not
extraction quality; ``--models local`` measures the real ``topic_extractor``.
"""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass

from evals.golden import Concept
from evals.metrics import contains_phrase, normalized_words
from qumind.core.topics.schemas import MAX_TOPICS
from tests.fakes.responders import ChatRequest, SourceBlock

_HASH_BYTES = 8


def _variant(sources: Sequence[SourceBlock]) -> int:
    seed = sources[0].text if sources else ""
    digest = hashlib.blake2b(seed.encode("utf-8"), digest_size=_HASH_BYTES).digest()
    return int.from_bytes(digest, "big")


@dataclass(frozen=True, slots=True)
class ConceptTopicResponder:
    concepts: tuple[Concept, ...]

    def __call__(self, request: ChatRequest) -> str:
        source_words = [(int(s.id), normalized_words(s.text)) for s in request.sources]
        variant = _variant(request.sources)
        topics = []
        for concept in self.concepts:
            phrases = [normalized_words(phrase) for phrase in concept.evidence]
            cited = [
                ordinal
                for ordinal, words in source_words
                if any(contains_phrase(words, phrase) for phrase in phrases)
            ]
            if cited:
                topics.append(
                    {
                        "label": concept.labels[variant % len(concept.labels)],
                        "description": concept.description,
                        "chunk_ordinals": cited,
                    }
                )
        return json.dumps({"topics": topics[:MAX_TOPICS]})

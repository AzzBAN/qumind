"""The eval's fake topic_extractor: one topic per gold concept found in the sources."""

import json

from evals.fake_topics import ConceptTopicResponder
from evals.golden import Concept
from tests.fakes.responders import ChatMessage, ChatRequest, ResponseMode, SourceBlock

LAHARS = Concept(
    id="lahars", labels=("Lahars", "Volcanic mudflows"), description="Mud.", evidence=("a lahar",)
)
FLOODS = Concept(id="floods", labels=("Floods",), description="Water.", evidence=("overflow",))
ASH = Concept(id="ash", labels=("Ash fall",), description="Ash.", evidence=("ash fell",))


def _request(*texts: str) -> ChatRequest:
    sources = tuple(SourceBlock(id=str(i), text=text) for i, text in enumerate(texts))
    return ChatRequest(
        model="fake-topic-extractor",
        messages=(ChatMessage(role="user", content=""),),
        mode=ResponseMode.JSON_SCHEMA,
        schema=None,
        sources=sources,
    )


def _topics(responder: ConceptTopicResponder, *texts: str) -> list[dict[str, object]]:
    payload = json.loads(responder(_request(*texts)))
    topics: list[dict[str, object]] = payload["topics"]
    return topics


def test_emits_one_topic_per_concept_citing_the_sources_with_its_evidence() -> None:
    responder = ConceptTopicResponder((LAHARS, FLOODS, ASH))

    topics = _topics(responder, "It moved as a lahar.", "Rivers overflow.", "Then ash fell.")

    assert [t["chunk_ordinals"] for t in topics] == [[0], [1], [2]]
    assert [t["description"] for t in topics] == ["Mud.", "Water.", "Ash."]


def test_skips_concepts_without_evidence_in_the_sources() -> None:
    responder = ConceptTopicResponder((LAHARS, FLOODS))

    topics = _topics(responder, "Rivers overflow.")

    assert [t["description"] for t in topics] == ["Water."]


def test_label_variant_is_deterministic_per_document() -> None:
    responder = ConceptTopicResponder((LAHARS,))

    first = _topics(responder, "It moved as a lahar.")
    again = _topics(responder, "It moved as a lahar.")

    assert first == again
    assert first[0]["label"] in LAHARS.labels


def test_different_documents_can_get_different_label_variants() -> None:
    responder = ConceptTopicResponder((LAHARS,))

    labels = {
        _topics(responder, f"Document {n} says it moved as a lahar.")[0]["label"] for n in range(20)
    }

    assert labels == set(LAHARS.labels)

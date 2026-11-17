"""Pure retrieval metrics: concept labels, evidence recall, purity, and topic matching."""

import pytest

from evals.golden import Concept
from evals.retrieval_metrics import (
    best_match,
    concept_completeness,
    concepts_in,
    evidence_recall,
    group_evenness,
    purity,
)

LAHARS = Concept(
    id="lahars",
    labels=("Lahars",),
    description="Volcanic mudflows.",
    evidence=("mudflows of ash and water", "as a lahar"),
)
FLOODS = Concept(
    id="river_floods",
    labels=("River floods",),
    description="Rivers overflowing.",
    evidence=("Rivers overflow their banks",),
)


def test_concepts_in_labels_text_with_every_concept_whose_evidence_it_contains() -> None:
    text = "Rain pours down the valleys as a lahar. Rivers overflow their banks."

    assert concepts_in(text, (LAHARS, FLOODS)) == frozenset({"lahars", "river_floods"})


def test_concepts_in_is_empty_for_text_without_evidence() -> None:
    assert concepts_in("Nothing relevant here.", (LAHARS, FLOODS)) == frozenset()


@pytest.mark.parametrize(
    ("texts", "expected"),
    [
        (("Mudflows of ash and water.", "It moved as a lahar."), 1.0),
        (("Mudflows of ash and water.",), 0.5),
        ((), 0.0),
    ],
)
def test_evidence_recall_is_the_share_of_phrases_found_in_any_text(
    texts: tuple[str, ...], expected: float
) -> None:
    assert evidence_recall(texts, LAHARS.evidence) == expected


def test_evidence_recall_of_no_phrases_is_rejected() -> None:
    with pytest.raises(ValueError, match="phrases"):
        evidence_recall(("text",), ())


def test_purity_known_value() -> None:
    memberships = [
        ("t1", frozenset({"a"})),
        ("t1", frozenset({"a"})),
        ("t1", frozenset({"b"})),
        ("t2", frozenset({"b"})),
    ]

    assert purity(memberships) == 0.75


def test_merging_two_concepts_into_one_topic_is_impure() -> None:
    assert purity([("t1", frozenset({"a"})), ("t1", frozenset({"b"}))]) == 0.5


def test_multi_label_member_counts_as_pure_when_it_carries_the_majority_label() -> None:
    memberships = [("t1", frozenset({"a"})), ("t1", frozenset({"a", "b"}))]

    assert purity(memberships) == 1.0


def test_purity_ignores_unlabelled_members_and_is_one_when_none_are_labelled() -> None:
    assert purity([("t1", frozenset({"a"})), ("t2", frozenset())]) == 1.0
    assert purity([]) == 1.0


def test_concept_completeness_counts_documents_reached_by_the_best_topic() -> None:
    mentions = [
        ("lahar-topic", "volcano", frozenset({"lahars", "ash"})),
        ("lahar-topic", "monsoon", frozenset({"lahars"})),
        ("ash-topic", "volcano", frozenset({"lahars", "ash"})),
        ("floods-a", "monsoon", frozenset({"floods"})),
        ("floods-b", "delta", frozenset({"floods"})),
    ]
    documents = {
        "lahars": frozenset({"volcano", "monsoon"}),
        "ash": frozenset({"volcano"}),
        "floods": frozenset({"monsoon", "delta"}),
    }

    # lahars 2/2, ash 1/1, floods split over two topics 1/2: (2 + 1 + 1) / 5
    assert concept_completeness(mentions, documents) == 0.8


def test_concept_completeness_of_an_unextracted_concept_is_zero() -> None:
    assert concept_completeness([], {"a": frozenset({"d1"})}) == 0.0
    assert concept_completeness([], {}) == 1.0


def test_best_match_picks_highest_jaccard_then_key() -> None:
    clusters = {
        "b-topic": frozenset({"c1", "c2"}),
        "a-topic": frozenset({"c1", "c2"}),
        "other": frozenset({"c9"}),
    }

    assert best_match(clusters, frozenset({"c1", "c2", "c3"})) == "a-topic"


def test_best_match_is_none_without_overlap() -> None:
    assert best_match({"t": frozenset({"c9"})}, frozenset({"c1"})) is None


def test_group_evenness_counts_missing_groups_as_zero() -> None:
    assert group_evenness({"g1": 500, "g2": 500}, ("g1", "g2", "g3", "g4")) == 0.5


def test_group_evenness_rejects_tokens_for_an_unknown_group() -> None:
    with pytest.raises(ValueError, match="unknown"):
        group_evenness({"g9": 1}, ("g1",))

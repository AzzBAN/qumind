"""Budgeted, topic-interleaved selection and settings of ``targeted`` (plan P1-37)."""

import uuid

import pytest

from qumind.core.retrieval.budget import TokenBudget
from qumind.core.retrieval.schemas import RetrievedChunk
from qumind.core.retrieval.targeted import TargetedSettings, select_within_budget
from qumind.core.retrieval.targeted_repo import RankedChunk

COLLECTION = uuid.uuid4()
DOCUMENT = uuid.uuid4()


def ranked(tokens: int = 10, chunk_id: uuid.UUID | None = None) -> RankedChunk:
    return RankedChunk(
        chunk=RetrievedChunk(
            chunk_id=chunk_id or uuid.uuid4(),
            collection_id=COLLECTION,
            document_id=DOCUMENT,
            document_key="d",
            ordinal=0,
            text="t",
            token_count=tokens,
            heading_trail=(),
            path_keys=(),
            page_start=None,
            page_end=None,
        ),
        path=[],
    )


def ids(chunks: list[RankedChunk]) -> list[uuid.UUID]:
    return [c.chunk.chunk_id for c in chunks]


def test_selection_takes_topics_in_turns_so_none_starves() -> None:
    a1, a2, b1 = ranked(), ranked(), ranked()

    chosen = select_within_budget([[a1, a2], [b1]], TokenBudget(max_tokens=20))

    assert ids(chosen) == ids([a1, b1])


def test_selection_counts_a_chunk_shared_by_two_topics_once() -> None:
    shared = ranked()
    only_b = ranked()

    chosen = select_within_budget([[shared], [shared, only_b]], TokenBudget(max_tokens=100))

    assert ids(chosen) == ids([shared, only_b])


def test_selection_skips_a_chunk_that_does_not_fit_but_keeps_smaller_ones() -> None:
    big, small = ranked(tokens=50), ranked(tokens=5)

    chosen = select_within_budget([[big, small]], TokenBudget(max_tokens=10))

    assert ids(chosen) == ids([small])


def test_selection_of_nothing_is_empty() -> None:
    assert select_within_budget([], TokenBudget(max_tokens=10)) == []


@pytest.mark.parametrize(
    ("field", "value"),
    [("chunks_per_topic", 0), ("max_distance", 0.0), ("max_distance", 2.5)],
)
def test_settings_reject_out_of_range_values(field: str, value: float) -> None:
    with pytest.raises(ValueError, match=field):
        TargetedSettings(**{field: value})  # type: ignore[arg-type]  # deliberately invalid

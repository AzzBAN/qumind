"""Pure coverage planning: budget split, minimums, rotation, overflow (plan P1-36, spec A13)."""

import uuid
from collections.abc import Sequence

import pytest

from qumind.core.retrieval.coverage import CoverageParams, plan_coverage
from qumind.core.retrieval.coverage_repo import ChunkCandidate, TopicLink

COLLECTION = uuid.uuid4()


def chunk(group: str, order: int, ordinal: int = 0, *, tokens: int = 10) -> ChunkCandidate:
    return ChunkCandidate(
        chunk_id=uuid.uuid4(),
        collection_id=COLLECTION,
        document_key=f"{group}-doc",
        ordinal=ordinal,
        token_count=tokens,
        path=((order, group),),
    )


def group_chunks(group: str, order: int, count: int, *, tokens: int = 10) -> list[ChunkCandidate]:
    return [chunk(group, order, ordinal, tokens=tokens) for ordinal in range(count)]


def params(
    budget: int,
    *,
    minimum: int = 20,
    recent: Sequence[uuid.UUID] = (),
    max_groups: int | None = None,
) -> CoverageParams:
    return CoverageParams(
        budget_tokens=budget,
        min_group_tokens=minimum,
        recent_topic_ids=frozenset(recent),
        max_groups=max_groups,
    )


def tokens_in(chosen: Sequence[uuid.UUID], candidates: Sequence[ChunkCandidate]) -> int:
    by_id = {c.chunk_id: c.token_count for c in candidates}
    return sum(by_id[cid] for cid in chosen if cid in by_id)


def test_plan_splits_budget_in_proportion_to_group_size() -> None:
    big, small = group_chunks("big", 1, 30), group_chunks("small", 2, 10)

    plan = plan_coverage([*big, *small], [], params(200))

    assert tokens_in(plan.chunk_ids, big) > 2 * tokens_in(plan.chunk_ids, small)
    assert tokens_in(plan.chunk_ids, small) >= 20
    assert tokens_in(plan.chunk_ids, [*big, *small]) <= 200


def test_plan_gives_every_group_its_minimum_even_when_tiny() -> None:
    huge, tiny = group_chunks("huge", 1, 200), group_chunks("tiny", 2, 3)

    plan = plan_coverage([*huge, *tiny], [], params(300, minimum=30))

    assert tokens_in(plan.chunk_ids, tiny) == 30
    assert plan.uncovered_group_keys == ()


def test_plan_caps_a_group_at_its_own_size() -> None:
    small, other = group_chunks("small", 1, 2), group_chunks("other", 2, 50)

    plan = plan_coverage([*small, *other], [], params(400))

    assert tokens_in(plan.chunk_ids, small) == 20


def test_plan_reports_uncovered_groups_in_path_order_when_budget_cannot_hold_all() -> None:
    candidates = [c for i, g in enumerate("abcd") for c in group_chunks(g, i, 5)]

    plan = plan_coverage(candidates, [], params(100, minimum=50))

    assert plan.uncovered_group_keys == ("c", "d")
    assert tokens_in(plan.chunk_ids, candidates) <= 100


def test_plan_prefers_groups_whose_topics_are_not_recent_when_overflowing() -> None:
    a, b, c = (group_chunks(g, i, 5) for i, g in enumerate("abc"))
    topic_a, topic_b, topic_c = (uuid.uuid4() for _ in range(3))
    links = [
        TopicLink(t, ch[0].chunk_id, 1.0) for t, ch in ((topic_a, a), (topic_b, b), (topic_c, c))
    ]

    plan = plan_coverage([*a, *b, *c], links, params(100, minimum=50, recent=[topic_a]))

    assert plan.uncovered_group_keys == ("a",)


def test_plan_max_groups_limits_represented_groups() -> None:
    candidates = [c for i, g in enumerate("abc") for c in group_chunks(g, i, 5)]

    plan = plan_coverage(candidates, [], params(1000, max_groups=2))

    assert plan.uncovered_group_keys == ("c",)


def test_plan_rotates_away_from_recent_topics_within_a_group() -> None:
    chunks = group_chunks("g", 1, 2)
    recent_topic, fresh_topic = uuid.uuid4(), uuid.uuid4()
    links = [
        TopicLink(recent_topic, chunks[0].chunk_id, 0.9),
        TopicLink(fresh_topic, chunks[1].chunk_id, 0.2),
    ]

    plan = plan_coverage(chunks, links, params(10, minimum=10, recent=[recent_topic]))

    assert plan.chunk_ids == (chunks[1].chunk_id,)


def test_plan_falls_back_to_recent_topics_when_all_are_recent() -> None:
    chunks = group_chunks("g", 1, 2)
    first, second = uuid.uuid4(), uuid.uuid4()
    links = [TopicLink(first, chunks[0].chunk_id, 0.9), TopicLink(second, chunks[1].chunk_id, 0.2)]

    plan = plan_coverage(chunks, links, params(10, minimum=10, recent=[first, second]))

    assert plan.chunk_ids == (chunks[0].chunk_id,)
    assert plan.uncovered_group_keys == ()


def test_plan_takes_each_topics_best_chunk_by_weight_first() -> None:
    chunks = group_chunks("g", 1, 3)
    topic_x, topic_y = uuid.uuid4(), uuid.uuid4()
    links = [
        TopicLink(topic_x, chunks[0].chunk_id, 0.3),
        TopicLink(topic_x, chunks[1].chunk_id, 0.8),
        TopicLink(topic_y, chunks[2].chunk_id, 0.5),
    ]

    plan = plan_coverage(chunks, links, params(20, minimum=20))

    assert set(plan.chunk_ids) == {chunks[1].chunk_id, chunks[2].chunk_id}


def test_plan_fills_with_unlinked_chunks_in_path_order_when_group_has_no_topics() -> None:
    chunks = group_chunks("g", 1, 4)

    plan = plan_coverage(chunks, [], params(20, minimum=20))

    assert plan.chunk_ids == (chunks[0].chunk_id, chunks[1].chunk_id)


def test_plan_is_deterministic() -> None:
    candidates = [c for i, g in enumerate("abc") for c in group_chunks(g, i, 6)]

    first = plan_coverage(candidates, [], params(90, minimum=30))
    second = plan_coverage(list(reversed(candidates)), [], params(90, minimum=30))

    assert first == second


def test_plan_of_nothing_is_empty() -> None:
    plan = plan_coverage([], [], params(100))

    assert plan.chunk_ids == ()
    assert plan.uncovered_group_keys == ()


@pytest.mark.parametrize("minimum", [0, -1])
def test_params_reject_non_positive_minimum(minimum: int) -> None:
    with pytest.raises(ValueError, match="min_group_tokens"):
        params(100, minimum=minimum)

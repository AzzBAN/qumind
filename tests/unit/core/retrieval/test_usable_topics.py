"""``usable_topics`` and ``retrieve`` share one predicate; ``usable_topics`` is cheap (B31)."""

import uuid
from collections.abc import Sequence
from typing import Any

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.documents.errors import CollectionNotFound
from qumind.core.retrieval import targeted
from qumind.core.retrieval.budget import TokenBudget
from qumind.core.retrieval.errors import NoUsableTopics
from qumind.core.retrieval.schemas import RetrievalScope, UsableTopics
from qumind.core.retrieval.targeted import TargetedRetriever
from qumind.core.topics.schemas import TopicResolution

NAMESPACE_ID = uuid.UUID("11111111-1111-1111-1111-111111111111")
COLLECTION_ID = uuid.UUID("33333333-3333-3333-3333-333333333333")
CANONICAL = uuid.UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
ALIAS = uuid.UUID("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")
ORPHAN = uuid.UUID("cccccccc-cccc-cccc-cccc-cccccccccccc")
UNKNOWN = uuid.UUID("dddddddd-dddd-dddd-dddd-dddddddddddd")
SCOPE = RetrievalScope(
    namespace_id=NAMESPACE_ID, collection_ids=(COLLECTION_ID,), embedding_model="m"
)
BUDGET = TokenBudget(max_tokens=1000)
SESSION: Any = object()  # fakes below never touch it


class FakeResolver:
    def __init__(self) -> None:
        self.calls = 0

    async def resolve_topic_ids(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        topic_ids: Sequence[uuid.UUID],
        *,
        collection_ids: Sequence[uuid.UUID],
    ) -> TopicResolution:
        self.calls += 1
        mapping = {CANONICAL: CANONICAL, ALIAS: CANONICAL, ORPHAN: ORPHAN}
        return TopicResolution(
            canonical_ids={t: mapping[t] for t in topic_ids if t in mapping},
            unknown_ids=tuple(t for t in topic_ids if t not in mapping),
            orphaned_ids=frozenset({ORPHAN}),
        )


class ExplodingRepo:
    """Any chunk or similarity access fails the test."""

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"usable_topics must not call {name}")


class FakeCollections:
    def __init__(self, *, found: int) -> None:
        self._found = found

    async def count_collections(
        self, session: AsyncSession, namespace_id: uuid.UUID, ids: Sequence[uuid.UUID]
    ) -> int:
        return self._found


class EmptyRankings:
    async def linked_chunks(self, *args: object, **kwargs: object) -> list[Any]:
        return []

    async def searchable_topic_ids(self, *args: object, **kwargs: object) -> set[uuid.UUID]:
        return set()

    async def nearest_chunks(self, *args: object, **kwargs: object) -> list[Any]:
        return []


def _retriever(repo: Any = None, *, found: int = 1) -> tuple[TargetedRetriever, FakeResolver]:
    resolver = FakeResolver()
    retriever = TargetedRetriever(
        resolver,
        repo or EmptyRankings(),
        FakeCollections(found=found),  # type: ignore[arg-type]
    )
    return retriever, resolver


CASES = [
    pytest.param([UNKNOWN], (), (UNKNOWN,), id="unknown"),
    pytest.param([ALIAS], (CANONICAL,), (), id="alias-to-canonical"),
    pytest.param([ORPHAN], (), (ORPHAN,), id="orphaned"),
    pytest.param([CANONICAL, UNKNOWN], (CANONICAL,), (UNKNOWN,), id="partly-unknown"),
    pytest.param([ALIAS, CANONICAL], (CANONICAL,), (), id="duplicates-merge"),
]


@pytest.mark.parametrize(("requested", "canonical", "dropped"), CASES)
async def test_usable_topics_matches_run_time_predicate(
    requested: list[uuid.UUID], canonical: tuple[uuid.UUID, ...], dropped: tuple[uuid.UUID, ...]
) -> None:
    retriever, _ = _retriever()

    resolution = await retriever.usable_topics(SESSION, SCOPE, requested)

    assert resolution == UsableTopics(canonical=canonical, dropped=dropped)
    if canonical:
        context = await retriever.retrieve(SESSION, SCOPE, requested, BUDGET)
        assert context.metadata.dropped_topic_ids == resolution.dropped
    else:
        with pytest.raises(NoUsableTopics) as caught:
            await retriever.retrieve(SESSION, SCOPE, requested, BUDGET)
        assert caught.value.data == {"reason": "no_usable_topics"}


async def test_usable_topics_loads_no_chunks_and_calls_no_model() -> None:
    retriever, resolver = _retriever(ExplodingRepo())

    await retriever.usable_topics(SESSION, SCOPE, [CANONICAL, ALIAS])

    assert resolver.calls == 1  # one resolve, no chunk repo, no embedder in reach


async def test_targeted_retrieve_and_usable_topics_share_one_predicate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    real = targeted.resolve_usable

    async def spy(*args: Any, **kwargs: Any) -> UsableTopics:
        calls.append("resolve_usable")
        return await real(*args, **kwargs)

    monkeypatch.setattr(targeted, "resolve_usable", spy)
    retriever, _ = _retriever()

    await retriever.usable_topics(SESSION, SCOPE, [CANONICAL])
    await retriever.retrieve(SESSION, SCOPE, [CANONICAL], BUDGET)

    assert calls == ["resolve_usable", "resolve_usable"]


async def test_usable_topics_unknown_collection_is_not_found() -> None:
    retriever, _ = _retriever(found=0)

    with pytest.raises(CollectionNotFound):
        await retriever.usable_topics(SESSION, SCOPE, [CANONICAL])


def test_no_usable_topics_carries_stable_reason() -> None:
    error = NoUsableTopics()

    assert error.code == "invalid_job_input"
    assert error.data == {"reason": "no_usable_topics"}

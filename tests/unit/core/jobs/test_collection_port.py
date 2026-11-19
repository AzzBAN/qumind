"""``DbCollections``: collection external keys to ids inside the job's namespace (plan B28)."""

import uuid
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.db.rls import RlsContext
from qumind.core.errors import InvalidInputError
from qumind.core.jobs.context import DbCollections
from qumind.core.jobs.errors import CollectionKeysEmpty, CollectionKeysNotFound

NAMESPACE_ID = uuid.UUID("11111111-1111-1111-1111-111111111111")
ID_A = uuid.UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
ID_B = uuid.UUID("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")


class FakeUnitOfWork:
    def __init__(self) -> None:
        self.contexts: list[RlsContext] = []

    @asynccontextmanager
    async def unit_of_work(self, context: RlsContext) -> AsyncIterator[AsyncSession]:
        self.contexts.append(context)
        yield object()  # type: ignore[misc]  # the fake repo never touches the session


class FakeCollectionRepo:
    def __init__(self, known: dict[str, uuid.UUID]) -> None:
        self._known = known
        self.calls: list[tuple[uuid.UUID, tuple[str, ...]]] = []

    async def ids_for_keys(
        self, session: AsyncSession, namespace_id: uuid.UUID, keys: Sequence[str]
    ) -> dict[str, uuid.UUID]:
        self.calls.append((namespace_id, tuple(keys)))
        return {k: v for k, v in self._known.items() if k in keys}


def _port(known: dict[str, uuid.UUID]) -> tuple[DbCollections, FakeUnitOfWork, FakeCollectionRepo]:
    db = FakeUnitOfWork()
    repo = FakeCollectionRepo(known)
    return DbCollections(db, NAMESPACE_ID, repo), db, repo


async def test_collection_port_resolves_keys_in_input_order_without_duplicates() -> None:
    port, _, repo = _port({"a": ID_A, "b": ID_B})

    ids = await port.ids_for_keys(["b", "a", "b"])

    assert ids == (ID_B, ID_A)
    assert len(repo.calls) == 1  # one query for all keys


async def test_collection_port_queries_only_its_own_namespace_context() -> None:
    port, db, repo = _port({"a": ID_A})

    await port.ids_for_keys(["a"])

    assert db.contexts == [RlsContext(namespace_id=NAMESPACE_ID)]
    assert repo.calls[0][0] == NAMESPACE_ID


async def test_collection_port_unknown_key_raises_invalid_job_input_listing_the_key() -> None:
    port, _, _ = _port({"a": ID_A})

    with pytest.raises(CollectionKeysNotFound) as caught:
        await port.ids_for_keys(["a", "ghost", "ghost", "phantom"])

    assert caught.value.code == "invalid_job_input"
    assert caught.value.data == {
        "reason": "collection_keys_not_found",
        "collection_keys": ["ghost", "phantom"],
    }
    assert isinstance(caught.value, InvalidInputError)


async def test_collection_port_rejects_empty_key_list() -> None:
    port, db, _ = _port({})

    with pytest.raises(CollectionKeysEmpty) as caught:
        await port.ids_for_keys([])

    assert isinstance(caught.value, InvalidInputError)
    assert caught.value.code == "invalid_job_input"
    assert caught.value.data == {"reason": "collection_keys_empty", "collection_keys": []}

    assert db.contexts == []


async def test_collection_port_ids_by_key_maps_each_distinct_key_to_its_own_id() -> None:
    port, _, repo = _port({"a": ID_A, "b": ID_B})

    mapping = await port.ids_by_key(["b", "a", "b"])

    assert mapping == {"b": ID_B, "a": ID_A}
    assert len(repo.calls) == 1


async def test_collection_port_ids_by_key_unknown_key_raises_not_found() -> None:
    port, _, _ = _port({"a": ID_A})

    with pytest.raises(CollectionKeysNotFound):
        await port.ids_by_key(["a", "ghost"])


async def test_collection_port_ids_by_key_rejects_empty_key_list() -> None:
    port, _, _ = _port({})

    with pytest.raises(CollectionKeysEmpty):
        await port.ids_by_key([])

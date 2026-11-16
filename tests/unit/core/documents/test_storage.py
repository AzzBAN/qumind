import uuid
from pathlib import Path

import pytest

from qumind.core.documents.storage import (
    InvalidStorageKeyError,
    LocalDiskFileStore,
    StoredFileMissing,
    storage_key,
    storage_prefix,
)


@pytest.fixture
def store(tmp_path: Path) -> LocalDiskFileStore:
    return LocalDiskFileStore(tmp_path / "files")


def _ids() -> tuple[uuid.UUID, uuid.UUID, uuid.UUID, uuid.UUID, uuid.UUID]:
    return (uuid.uuid4(), uuid.uuid4(), uuid.uuid4(), uuid.uuid4(), uuid.uuid4())


async def test_put_get_delete_roundtrip(store: LocalDiskFileStore) -> None:
    key = storage_key(*_ids())

    await store.put(key, b"hello")
    assert await store.get(key) == b"hello"

    await store.delete_prefix(key)
    with pytest.raises(StoredFileMissing):
        await store.get(key)


async def test_delete_prefix_removes_only_that_namespace(store: LocalDiskFileStore) -> None:
    client, ns_a, col, doc, file_id = _ids()
    ns_b = uuid.uuid4()
    key_a = storage_key(client, ns_a, col, doc, file_id)
    key_b = storage_key(client, ns_b, col, doc, file_id)
    await store.put(key_a, b"a")
    await store.put(key_b, b"b")

    await store.delete_prefix(storage_prefix(client, ns_a))

    with pytest.raises(StoredFileMissing):
        await store.get(key_a)
    assert await store.get(key_b) == b"b"


async def test_delete_prefix_removes_only_that_document_or_collection(
    store: LocalDiskFileStore,
) -> None:
    client, ns, col, doc, file_id = _ids()
    doc2, col2 = uuid.uuid4(), uuid.uuid4()
    k1 = storage_key(client, ns, col, doc, file_id)
    k1b = storage_key(client, ns, col, doc, uuid.uuid4())
    k2 = storage_key(client, ns, col, doc2, file_id)
    k3 = storage_key(client, ns, col2, doc, file_id)
    for k in (k1, k1b, k2, k3):
        await store.put(k, b"x")

    await store.delete_prefix(storage_prefix(client, ns, col, doc))
    for gone in (k1, k1b):
        with pytest.raises(StoredFileMissing):
            await store.get(gone)
    assert await store.get(k2) == b"x"

    await store.delete_prefix(storage_prefix(client, ns, col))
    with pytest.raises(StoredFileMissing):
        await store.get(k2)
    assert await store.get(k3) == b"x"


async def test_delete_missing_prefix_is_noop(store: LocalDiskFileStore) -> None:
    await store.delete_prefix(storage_prefix(uuid.uuid4(), uuid.uuid4()))
    await store.delete_prefix(storage_prefix(uuid.uuid4(), uuid.uuid4()))


@pytest.mark.parametrize(
    "bad",
    ["../x", "a/../../x", "/abs/path", "a//b", "a/./b", "a\\b", "", "a/b\x00c", "a/.."],
)
async def test_storage_key_rejects_path_traversal(store: LocalDiskFileStore, bad: str) -> None:
    with pytest.raises(InvalidStorageKeyError):
        await store.put(bad, b"x")
    with pytest.raises(InvalidStorageKeyError):
        await store.get(bad)
    with pytest.raises(InvalidStorageKeyError):
        await store.delete_prefix(bad)


async def test_delete_prefix_does_not_match_sibling_with_shared_string_prefix(
    store: LocalDiskFileStore,
) -> None:
    await store.put("ab/c", b"x")

    await store.delete_prefix("a")

    assert await store.get("ab/c") == b"x"


async def test_symlink_escape_is_rejected(store: LocalDiskFileStore, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret").write_bytes(b"s")
    root = tmp_path / "files"
    root.mkdir(exist_ok=True)
    (root / "link").symlink_to(outside)

    with pytest.raises(InvalidStorageKeyError):
        await store.get("link/secret")


async def test_get_missing_object_raises_stored_file_missing(store: LocalDiskFileStore) -> None:
    with pytest.raises(StoredFileMissing) as info:
        await store.get(storage_key(*_ids()))

    assert info.value.code == "stored_file_missing"

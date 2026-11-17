import uuid

from qumind.core.documents.namespace_files import NamespaceFileRemover
from qumind.core.documents.storage import storage_prefix
from tests.fakes.file_store import FakeFileStore


async def test_removes_only_the_namespaces_prefix() -> None:
    app, mine, other = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    store = FakeFileStore()
    store.objects = {
        f"{storage_prefix(app, mine)}/c/d/f": b"1",
        f"{storage_prefix(app, other)}/c/d/f": b"2",
    }

    await NamespaceFileRemover(store).delete_namespace_files(app, mine)

    assert list(store.objects) == [f"{storage_prefix(app, other)}/c/d/f"]

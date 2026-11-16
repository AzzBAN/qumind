"""In-memory ``FileStore`` (no disk); ``events`` records call order for tests."""

from qumind.core.documents.storage import StoredFileMissing


class FakeFileStore:
    def __init__(self, events: list[str] | None = None) -> None:
        self.objects: dict[str, bytes] = {}
        self.events = events if events is not None else []
        self.fail_on_put = False
        self.fail_on_delete = False

    async def put(self, key: str, data: bytes) -> None:
        self.events.append("put")
        if self.fail_on_put:
            msg = "disk full"
            raise OSError(msg)
        self.objects[key] = data

    async def get(self, key: str) -> bytes:
        try:
            return self.objects[key]
        except KeyError as e:
            raise StoredFileMissing from e

    async def delete_prefix(self, prefix: str) -> None:
        if self.fail_on_delete:
            msg = "storage offline"
            raise OSError(msg)
        for key in [k for k in self.objects if k.startswith(prefix + "/") or k == prefix]:
            del self.objects[key]

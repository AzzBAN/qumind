"""Scripted ``ContentFetcher``: no sockets, no DNS. Counts calls and can hook mid-fetch."""

from collections.abc import Awaitable, Callable

from qumind.core.ingestion.fetcher import FetchedFile
from qumind.core.ingestion.parsers import MediaType

type Hook = Callable[[], Awaitable[None]]

DEFAULT_BODY = b"# Fotosintesis\n\nTumbuhan mengubah cahaya menjadi energi.\n"


class FakeFetcher:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.result: FetchedFile | Exception = FetchedFile(DEFAULT_BODY, MediaType.MARKDOWN)
        self.during: Hook | None = None  # runs while the "download" is in flight

    async def fetch(self, url: str) -> FetchedFile:
        self.calls.append(url)
        if self.during is not None:
            await self.during()
        if isinstance(self.result, Exception):
            raise self.result
        return self.result

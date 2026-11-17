"""``ConcurrencyLimitedFetcher`` caps simultaneous downloads per process."""

import asyncio
from typing import cast

import pytest

from qumind.core.ingestion.fetcher import ConcurrencyLimitedFetcher, FetchedFile, UrlFetcher


class SlowInner:
    def __init__(self) -> None:
        self.active = 0
        self.peak = 0

    async def fetch(self, url: str) -> FetchedFile:
        self.active += 1
        self.peak = max(self.peak, self.active)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        self.active -= 1
        return cast(FetchedFile, url)

    async def aclose(self) -> None:
        return None


async def test_in_flight_fetches_never_exceed_the_cap() -> None:
    inner = SlowInner()
    limited = ConcurrencyLimitedFetcher(cast(UrlFetcher, inner), max_concurrency=2)

    await asyncio.gather(*(limited.fetch(f"u{i}") for i in range(6)))

    assert inner.peak == 2


def test_cap_must_be_positive() -> None:
    with pytest.raises(ValueError, match="positive"):
        ConcurrencyLimitedFetcher(cast(UrlFetcher, SlowInner()), max_concurrency=0)

"""Scripted ``WebhookSender``: records every post, answers with a status or raises."""

from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = ["RecordedPost", "ScriptedSender"]


@dataclass(frozen=True, slots=True)
class RecordedPost:
    url: str
    body: bytes
    headers: Mapping[str, str]


@dataclass(slots=True)
class ScriptedSender:
    """``script`` holds one entry per call (the last repeats): a status code or an exception."""

    script: list[int | Exception] = field(default_factory=lambda: [200])
    posts: list[RecordedPost] = field(default_factory=list)

    async def post(self, url: str, *, body: bytes, headers: Mapping[str, str]) -> int:
        self.posts.append(RecordedPost(url, body, dict(headers)))
        step = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(step, Exception):
            raise step
        return step

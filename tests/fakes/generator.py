"""Deterministic responder for ``grounded_generation`` replies (plan P2B-06).

``GeneratorResponder`` reads the reply format the pipeline sends (``json_schema`` mode): an
envelope ``{"items": [...]}`` whose ``maxItems`` is the task's ``count`` and whose item holds
``data`` (the client's normalized schema) and ``cited_source_ids`` (an enum of the labels
shown). It returns ``count`` items, or ``max_results`` when that is smaller. Item ``i`` is
synthesized from source block ``i mod n`` alone and cites only that label, so a word-overlap
verifier finds it supported. Without a schema it returns an empty envelope.

Script one-off replies (bad items, hostile output) with ``FakeModelServer.script``.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

from tests.fakes.responders import ChatRequest, Responder, ResponseMode, synthesize_instance

EMPTY_REPLY: Final = json.dumps({"items": []})


def is_generation_request(request: ChatRequest) -> bool:
    """Whether the request asks for the generation envelope (not a verifier reply)."""
    properties = (request.schema or {}).get("properties", {})
    return isinstance(properties, Mapping) and "items" in properties


@dataclass(frozen=True, slots=True)
class GeneratorResponder:
    max_results: int | None = None

    def __call__(self, request: ChatRequest) -> str:
        if request.mode is not ResponseMode.JSON_SCHEMA or not is_generation_request(request):
            return EMPTY_REPLY
        assert request.schema is not None
        items_schema: Mapping[str, Any] = request.schema["properties"]["items"]
        count = int(items_schema.get("maxItems", 1))
        if self.max_results is not None:
            count = min(count, self.max_results)
        data_schema = items_schema["items"]["properties"]["data"]
        sources = request.sources
        if not sources:
            return EMPTY_REPLY
        items = []
        for i in range(count):
            source = sources[i % len(sources)]
            items.append(
                {
                    "data": synthesize_instance(data_schema, [source]),
                    "cited_source_ids": [source.id],
                }
            )
        return json.dumps({"items": items})


@dataclass(frozen=True, slots=True)
class RoutingResponder:
    """One chat model that answers generation and verifier requests alike (``model_role:
    verifier`` points generation at the verifier model)."""

    generator: Responder
    verifier: Responder

    def __call__(self, request: ChatRequest) -> str:
        if is_generation_request(request):
            return self.generator(request)
        return self.verifier(request)


__all__ = ["EMPTY_REPLY", "GeneratorResponder", "RoutingResponder", "is_generation_request"]

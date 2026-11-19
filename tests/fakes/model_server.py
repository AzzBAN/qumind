"""In-process OpenAI-compatible fake model server (plan B4a).

Serves ``/v1/chat/completions``, ``/v1/embeddings``, and ``/v1/models`` as a Starlette ASGI
app. The model name in the request selects the behaviour, so each gateway role points at its
own fake model (``fake-generator``, ``fake-verifier``, ...). Unit tests use
``FakeModelServer.client()``: an ``httpx.AsyncClient`` over an in-process transport (no
network) that enforces the client's read timeout, which ``httpx.ASGITransport`` alone does
not. Integration tests, the CLI, and evals can run it over HTTP:
``uv run python -m tests.fakes.model_server --port 8089``.

Replies are deterministic. By default a ``SchemaResponder`` answers each chat model; tests can
script replies or faults per model with ``FakeModelServer.script``. Scripted items are used
first, in order, then the default responder takes over.

Request bodies accept unknown OpenAI parameters (``temperature``, ``seed``, ...) and ignore
them, like a real server. Not implemented: streaming, tool calls, and a rerank endpoint.
"""

import argparse
import asyncio
import itertools
import json
from collections import defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Self

import httpx
import uvicorn
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from qumind.core.config import DEFAULT_EMBEDDING_DIMENSIONS, ModelRole
from tests.fakes.embedder import FakeEmbedder
from tests.fakes.responders import (
    ChatMessage,
    ChatRequest,
    JsonSchema,
    Responder,
    ResponseMode,
    SchemaResponder,
    parse_source_blocks,
)
from tests.fakes.topic_extractor import TopicExtractorResponder
from tests.fakes.verifier import VerifierResponder

DEFAULT_BASE_URL = "http://fake-model-server/v1"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8089
DEFAULT_CLIENT_TIMEOUT_S = 10.0
DEFAULT_HANG_S = 60.0
FIXED_CREATED = 1_767_225_600  # 2026-01-01T00:00:00Z, keeps responses deterministic
OWNER = "qumind-fake"
INVALID_JSON_CONTENT = '{"unterminated": '
SCHEMA_VIOLATION_CONTENT = '["fake-schema-violation"]'
MALFORMED_BODY = b'{"choices": [ <truncated'
HTTP_BAD_REQUEST = 400
HTTP_NOT_FOUND = 404
HTTP_TOO_MANY_REQUESTS = 429
HTTP_SERVER_ERROR = 500

DEFAULT_ROLE_MODELS: Mapping[ModelRole, str] = {
    ModelRole.GENERATOR: "fake-generator",
    ModelRole.VERIFIER: "fake-verifier",
    ModelRole.TOPIC_EXTRACTOR: "fake-topic-extractor",
    ModelRole.EMBEDDER: "fake-embedder",
}


# --- faults ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class HttpError:
    """Reply with this status and an OpenAI-style error body (5xx, 429, ...).

    ``retry_after_s`` adds a ``Retry-After`` header (whole seconds), as servers do on 429.
    """

    status_code: int = HTTP_SERVER_ERROR
    message: str = "fake server error"
    retry_after_s: int | None = None


@dataclass(frozen=True, slots=True)
class Redirect:
    """Reply with a 3xx status and a ``Location`` header, and no body.

    A client that follows it sends a second request to the same in-process app, which the
    server records, so tests can prove redirects are not followed.
    """

    status_code: int
    location: str


@dataclass(frozen=True, slots=True)
class Timeout:
    """Stall for ``hang_s`` before replying normally; a shorter client timeout fires first."""

    hang_s: float = DEFAULT_HANG_S


@dataclass(frozen=True, slots=True)
class InvalidJsonContent:
    """HTTP 200 with assistant content that is not parseable JSON (chat only)."""


@dataclass(frozen=True, slots=True)
class SchemaViolation:
    """HTTP 200 with valid JSON content that violates the requested schema (chat only)."""


@dataclass(frozen=True, slots=True)
class MalformedBody:
    """HTTP 200 whose response body itself is not JSON."""


type Fault = HttpError | Redirect | Timeout | InvalidJsonContent | SchemaViolation | MalformedBody
type ScriptItem = str | Mapping[str, Any] | Fault


@dataclass(frozen=True, slots=True)
class RecordedRequest:
    path: str
    model: str
    body: Mapping[str, Any]
    authorization: str | None = None


# --- request bodies (unknown OpenAI parameters are ignored, as real servers do) -----------


class _Body(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class _ContentPart(_Body):
    type: str
    text: str | None = None


class _Message(_Body):
    role: str
    content: str | list[_ContentPart] | None = None

    def text(self) -> str:
        if self.content is None or isinstance(self.content, str):
            return self.content or ""
        return "\n".join(p.text for p in self.content if p.text)


class _JsonSchemaSpec(_Body):
    name: str
    schema_: dict[str, Any] = Field(alias="schema")
    strict: bool | None = None


class _ResponseFormat(_Body):
    type: Literal["text", "json_object", "json_schema"]
    json_schema: _JsonSchemaSpec | None = None

    @model_validator(mode="after")
    def _schema_present(self) -> Self:
        if self.type == "json_schema" and self.json_schema is None:
            msg = "response_format json_schema requires a json_schema object"
            raise ValueError(msg)
        return self


class _ChatBody(_Body):
    model: str
    messages: list[_Message] = Field(min_length=1)
    response_format: _ResponseFormat | None = None


class _EmbeddingsBody(_Body):
    model: str
    input: str | Annotated[list[str], Field(min_length=1)]
    encoding_format: Literal["float"] = "float"


# --- in-process transport -------------------------------------------------------------


class _TimeoutEnforcingTransport(httpx.AsyncBaseTransport):
    """ASGI transport that raises ``httpx.ReadTimeout`` once the read timeout elapses."""

    def __init__(self, app: Starlette) -> None:
        self._inner = httpx.ASGITransport(app=app)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        read_timeout = request.extensions.get("timeout", {}).get("read")
        if read_timeout is None:
            return await self._inner.handle_async_request(request)
        try:
            async with asyncio.timeout(read_timeout):
                return await self._inner.handle_async_request(request)
        except TimeoutError as exc:
            msg = "fake model server did not respond within the read timeout"
            raise httpx.ReadTimeout(msg, request=request) from exc

    async def aclose(self) -> None:
        await self._inner.aclose()


# --- server ---------------------------------------------------------------------------


class FakeModelServer:
    """OpenAI-compatible fake; chat and embedding models are routed by model name."""

    def __init__(
        self,
        *,
        chat_models: Mapping[str, Responder] | None = None,
        embedding_models: Mapping[str, FakeEmbedder] | None = None,
        latency_s: float = 0.0,
    ) -> None:
        self._chat = dict(chat_models or {})
        self._embedding = dict(embedding_models or {})
        if overlap := self._chat.keys() & self._embedding.keys():
            msg = f"model names registered as both chat and embedding: {sorted(overlap)}"
            raise ValueError(msg)
        self._latency_s = latency_s
        self._scripts: defaultdict[str, deque[ScriptItem]] = defaultdict(deque)
        self._requests: list[RecordedRequest] = []
        self._in_flight: defaultdict[str, int] = defaultdict(int)
        self._max_in_flight: defaultdict[str, int] = defaultdict(int)
        self._ids = itertools.count(1)
        self.app = Starlette(
            routes=[
                Route("/v1/chat/completions", self._chat_completions, methods=["POST"]),
                Route("/v1/embeddings", self._embeddings, methods=["POST"]),
                Route("/v1/models", self._models, methods=["GET"]),
            ]
        )

    @classmethod
    def with_default_models(
        cls,
        *,
        embedding_dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
        latency_s: float = 0.0,
        topic_responder: Responder | None = None,
        verifier_responder: Responder | None = None,
    ) -> Self:
        """``topic_responder`` and ``verifier_responder`` answer the ``topic_extractor`` and
        ``verifier`` models (default: schema-driven; ``VerifierResponder`` judges claims)."""
        chat_roles = (ModelRole.GENERATOR, ModelRole.VERIFIER, ModelRole.TOPIC_EXTRACTOR)
        chat_models: dict[str, Responder] = {
            DEFAULT_ROLE_MODELS[r]: SchemaResponder() for r in chat_roles
        }
        if topic_responder is not None:
            chat_models[DEFAULT_ROLE_MODELS[ModelRole.TOPIC_EXTRACTOR]] = topic_responder
        if verifier_responder is not None:
            chat_models[DEFAULT_ROLE_MODELS[ModelRole.VERIFIER]] = verifier_responder
        return cls(
            chat_models=chat_models,
            embedding_models={
                DEFAULT_ROLE_MODELS[ModelRole.EMBEDDER]: FakeEmbedder(embedding_dimensions)
            },
            latency_s=latency_s,
        )

    # -- test controls -----------------------------------------------------------------

    def script(self, model: str, *items: ScriptItem) -> None:
        """Queue replies or faults for ``model``; they are consumed one per request."""
        if model not in self._chat and model not in self._embedding:
            msg = f"unknown model {model!r}"
            raise ValueError(msg)
        if model in self._embedding:
            transport_faults = HttpError | Redirect | Timeout | MalformedBody
            content = [i for i in items if not isinstance(i, transport_faults)]
            if content:
                msg = (
                    f"embedding model {model!r} only accepts HttpError, Redirect, Timeout,"
                    " MalformedBody"
                )
                raise ValueError(msg)
        self._scripts[model].extend(items)

    @property
    def requests(self) -> tuple[RecordedRequest, ...]:
        return tuple(self._requests)

    def in_flight(self, model: str) -> int:
        return self._in_flight[model]

    def max_in_flight(self, model: str) -> int:
        return self._max_in_flight[model]

    def transport(self) -> httpx.AsyncBaseTransport:
        return _TimeoutEnforcingTransport(self.app)

    def client(
        self,
        *,
        timeout: float | None = DEFAULT_CLIENT_TIMEOUT_S,
        base_url: str = DEFAULT_BASE_URL,
    ) -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=base_url, transport=self.transport(), timeout=timeout)

    # -- endpoints ---------------------------------------------------------------------

    async def _chat_completions(self, request: Request) -> Response:
        parsed = await _parse(request, _ChatBody)
        if isinstance(parsed, Response):
            return parsed
        body, raw = parsed
        return await self._dispatch(
            request, body.model, raw, self._chat, lambda item: self._chat_reply(body, item)
        )

    async def _embeddings(self, request: Request) -> Response:
        parsed = await _parse(request, _EmbeddingsBody)
        if isinstance(parsed, Response):
            return parsed
        body, raw = parsed
        return await self._dispatch(
            request, body.model, raw, self._embedding, lambda _: self._embed_reply(body)
        )

    async def _models(self, _: Request) -> Response:
        names = sorted(self._chat.keys() | self._embedding.keys())
        data = [
            {"id": n, "object": "model", "created": FIXED_CREATED, "owned_by": OWNER} for n in names
        ]
        return JSONResponse({"object": "list", "data": data})

    async def _dispatch(
        self,
        request: Request,
        model: str,
        raw: Mapping[str, Any],
        registry: Mapping[str, object],
        reply: Callable[[ScriptItem | None], Response],
    ) -> Response:
        recorded = RecordedRequest(
            path=request.url.path,
            model=model,
            body=raw,
            authorization=request.headers.get("authorization"),
        )
        self._requests.append(recorded)
        if model not in registry:
            return _error(HTTP_NOT_FOUND, f"model {model!r} not found", code="model_not_found")
        self._in_flight[model] += 1
        self._max_in_flight[model] = max(self._max_in_flight[model], self._in_flight[model])
        try:
            if self._latency_s > 0:
                await asyncio.sleep(self._latency_s)
            item = self._scripts[model].popleft() if self._scripts[model] else None
            if isinstance(item, Timeout):
                await asyncio.sleep(item.hang_s)
                item = None
            if isinstance(item, HttpError):
                return _error(item.status_code, item.message, retry_after_s=item.retry_after_s)
            if isinstance(item, Redirect):
                return Response(status_code=item.status_code, headers={"Location": item.location})
            if isinstance(item, MalformedBody):
                return Response(MALFORMED_BODY, media_type="application/json")
            return reply(item)
        finally:
            self._in_flight[model] -= 1

    def _chat_reply(self, body: _ChatBody, item: ScriptItem | None) -> Response:
        request = _to_chat_request(body)
        content = self._chat_content(request, item)
        prompt_tokens = max(1, sum(_count_tokens(m.content) for m in request.messages))
        completion_tokens = max(1, _count_tokens(content))
        return JSONResponse(
            {
                "id": f"chatcmpl-fake-{next(self._ids)}",
                "object": "chat.completion",
                "created": FIXED_CREATED,
                "model": body.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": _usage(prompt_tokens, completion_tokens),
            }
        )

    def _chat_content(self, request: ChatRequest, item: ScriptItem | None) -> str:
        match item:
            case None:
                return self._chat[request.model](request)
            case str():
                return item
            case InvalidJsonContent():
                return INVALID_JSON_CONTENT
            case SchemaViolation():
                return _schema_violation(request.schema)
            case Mapping():
                return json.dumps(item)
            case _:  # pragma: no cover - faults handled by _dispatch never reach here
                msg = f"unexpected script item {item!r}"
                raise AssertionError(msg)

    def _embed_reply(self, body: _EmbeddingsBody) -> Response:
        texts = [body.input] if isinstance(body.input, str) else body.input
        vectors = self._embedding[body.model].embed_many(texts)
        data = [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vectors)]
        tokens = max(1, sum(_count_tokens(t) for t in texts))
        usage = {"prompt_tokens": tokens, "total_tokens": tokens}
        return JSONResponse({"object": "list", "data": data, "model": body.model, "usage": usage})


# --- helpers --------------------------------------------------------------------------


async def _parse[T: _Body](
    request: Request, schema: type[T]
) -> tuple[T, Mapping[str, Any]] | Response:
    try:
        raw = json.loads(await request.body())
    except ValueError:
        return _error(HTTP_BAD_REQUEST, "request body is not valid JSON")
    if not isinstance(raw, dict):
        return _error(HTTP_BAD_REQUEST, "request body must be a JSON object")
    try:
        return schema.model_validate(raw), raw
    except ValidationError as exc:
        return _error(HTTP_BAD_REQUEST, f"invalid request ({exc.error_count()} errors)")


def _to_chat_request(body: _ChatBody) -> ChatRequest:
    messages = tuple(ChatMessage(role=m.role, content=m.text()) for m in body.messages)
    response_format = body.response_format
    mode = ResponseMode(response_format.type) if response_format else ResponseMode.TEXT
    spec = response_format.json_schema if response_format else None
    return ChatRequest(
        model=body.model,
        messages=messages,
        mode=mode,
        schema=spec.schema_ if spec else None,
        sources=parse_source_blocks("\n".join(m.content for m in messages)),
    )


def _schema_violation(schema: JsonSchema | None) -> str:
    """Valid JSON of the wrong top-level type, so any object (or array) schema rejects it."""
    if schema is not None and schema.get("type") == "array":
        return "{}"
    return SCHEMA_VIOLATION_CONTENT


def _count_tokens(text: str) -> int:
    return len(text.split())


def _usage(prompt_tokens: int, completion_tokens: int) -> dict[str, int]:
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def _error_type(status_code: int) -> str:
    if status_code == HTTP_TOO_MANY_REQUESTS:
        return "rate_limit_error"
    if status_code >= HTTP_SERVER_ERROR:
        return "server_error"
    return "invalid_request_error"


def _error(
    status_code: int, message: str, *, code: str | None = None, retry_after_s: int | None = None
) -> JSONResponse:
    error = {"message": message, "type": _error_type(status_code), "param": None, "code": code}
    headers = {"Retry-After": str(retry_after_s)} if retry_after_s is not None else None
    return JSONResponse({"error": error}, status_code=status_code, headers=headers)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the Qumind fake model server over HTTP.")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--embedding-dimensions", type=int, default=DEFAULT_EMBEDDING_DIMENSIONS)
    args = parser.parse_args(argv)
    server = FakeModelServer.with_default_models(
        embedding_dimensions=args.embedding_dimensions,
        topic_responder=TopicExtractorResponder(),
        verifier_responder=VerifierResponder(),
    )
    uvicorn.run(server.app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

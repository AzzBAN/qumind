"""Pure-ASGI middleware: request id (bound to structlog) and request body size limit."""

import uuid
from http import HTTPStatus

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from qumind.api.errors import REQUEST_ID_HEADER, PayloadTooLarge, error_response
from qumind.core.config import Settings
from qumind.core.observability import bind_context, clear_context

MAX_REQUEST_ID_LENGTH = 128
_REQUEST_ID_HEADER_LOWER = REQUEST_ID_HEADER.lower().encode()


def _accept_request_id(raw: str) -> str | None:
    """Echo a caller-supplied id only if it is short and printable (no log/header injection)."""
    if 0 < len(raw) <= MAX_REQUEST_ID_LENGTH and raw.isascii() and raw.isprintable():
        return raw
    return None


class RequestIdMiddleware:
    """Assign ``request_id`` (caller's ``X-Request-Id`` or a new UUID4) and bind it to logs."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        supplied = next(
            (v.decode("latin-1") for k, v in scope["headers"] if k == _REQUEST_ID_HEADER_LOWER),
            "",
        )
        request_id = _accept_request_id(supplied) or str(uuid.uuid4())
        scope.setdefault("state", {})["request_id"] = request_id
        clear_context()
        bind_context(request_id=request_id)

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = [h for h in message["headers"] if h[0] != _REQUEST_ID_HEADER_LOWER]
                headers.append((_REQUEST_ID_HEADER_LOWER, request_id.encode("latin-1")))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self._app(scope, receive, send_with_id)
        finally:
            clear_context()


class BodySizeLimitMiddleware:
    """Reject bodies over ``max_request_body_bytes`` with 413 (never truncate, D19).

    Checks ``Content-Length`` up front, and counts streamed bytes for chunked bodies.
    """

    def __init__(self, app: ASGIApp, settings: Settings) -> None:
        self._app = app
        self._settings = settings
        self._limit = settings.max_request_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        declared = next((v for k, v in scope["headers"] if k == b"content-length"), None)
        if declared is not None and declared.isdigit() and int(declared) > self._limit:
            await self._reject(scope, receive, send)
            return

        received = 0

        async def counting_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self._limit:
                    raise PayloadTooLarge
            return message

        await self._app(scope, counting_receive, send)

    async def _reject(self, scope: Scope, receive: Receive, send: Send) -> None:
        request_id = scope.get("state", {}).get("request_id")
        response = error_response(
            self._settings,
            status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            code="payload_too_large",
            message="The request body is too large",
            request_id=request_id if isinstance(request_id, str) else None,
        )
        await response(scope, receive, send)

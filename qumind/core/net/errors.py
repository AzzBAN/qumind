"""Egress guard errors. Messages are client-safe: no address, port, host, or reason in them."""

from enum import StrEnum

from qumind.core.errors import QumindError


class InvalidUrlReason(StrEnum):
    """Why a URL failed validation. Server-side only (logs, tests); never put it in a message."""

    TOO_LONG = "too_long"
    INVALID_CHARACTERS = "invalid_characters"
    MALFORMED = "malformed"
    SCHEME = "scheme"
    NO_HOST = "no_host"
    USERINFO = "userinfo"
    PORT = "port"
    LOCAL_HOSTNAME = "local_hostname"
    ADDRESS = "address"
    HOST_NOT_ALLOWED = "host_not_allowed"


class BlockReason(StrEnum):
    """Why a connection was refused. Server-side only."""

    SCHEME = "scheme"
    PORT = "port"
    HOST_NOT_ALLOWED = "host_not_allowed"
    ADDRESS = "address"
    PEER_ADDRESS = "peer_address"


class InvalidEgressUrl(QumindError):  # noqa: N818  # reads as the event, like NamespaceNotFound
    """The URL is not acceptable for a server-side request (HTTP 422 at the edge)."""

    code = "invalid_egress_url"
    default_message = "The URL is not allowed"

    def __init__(self, reason: InvalidUrlReason) -> None:
        self.reason = reason
        super().__init__()


class EgressBlocked(QumindError):  # noqa: N818  # reads as the event, like NamespaceNotFound
    """A connection was refused because its target is not a permitted public destination."""

    code = "egress_blocked"
    default_message = "The request target is not allowed"

    def __init__(self, reason: BlockReason) -> None:
        self.reason = reason
        super().__init__()

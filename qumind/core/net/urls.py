"""Request-time URL validation (D30). Never logs or echoes the URL."""

import ipaddress
import re
import socket

import httpx

from qumind.core.net.errors import InvalidEgressUrl, InvalidUrlReason
from qumind.core.net.policy import AddressPolicy, normalize_host

MAX_URL_CHARS = 2048
HTTPS = "https"
LOCALHOST = "localhost"
DEFAULT_HTTPS_PORT = 443
MAX_HOST_CHARS = 253
MAX_LABEL_CHARS = 63
_LABEL_RE = re.compile(r"[a-z0-9_]([a-z0-9_-]*[a-z0-9_])?")
_ASCII_PRINTABLE_START = 0x21  # everything below, plus DEL, is a control character or a space
_DEL = 0x7F


def _has_invalid_characters(raw: str, *, query_start: int) -> bool:
    for index, char in enumerate(raw):
        code = ord(char)
        if code < _ASCII_PRINTABLE_START or code == _DEL:
            return True
        # "%" is legitimate percent-encoding after the authority; only the authority is strict.
        if char == "\\" or (char == "%" and index < query_start):
            return True
    return False


def _authority_end(raw: str) -> int:
    start = raw.find("//")
    if start < 0:
        return 0
    end = len(raw)
    for sep in "/?#":
        found = raw.find(sep, start + 2)
        if found >= 0:
            end = min(end, found)
    return end


def _legacy_ipv4(host: str) -> str | None:
    """Dotted form of any host ``inet_aton`` accepts (decimal, octal, hex, short forms)."""
    try:
        return socket.inet_ntoa(socket.inet_aton(host))
    except (OSError, ValueError):
        return None


def _is_local_hostname(host: str) -> bool:
    return host == LOCALHOST or host.endswith(f".{LOCALHOST}")


def _decoded_host(url: httpx.URL) -> str:
    try:
        return url.host  # decodes IDNA lazily, so a bad A-label only fails here
    except UnicodeError as e:
        raise InvalidEgressUrl(InvalidUrlReason.MALFORMED) from e


def _authority_host(raw: str) -> str:
    start = raw.find("//")
    authority = raw[start + 2 : _authority_end(raw)] if start >= 0 else ""
    return authority.rpartition("@")[2].partition(":")[0]


def _parse(raw: str) -> httpx.URL:
    try:
        return httpx.URL(raw)
    except UnicodeError as e:  # includes idna.IDNAError (e.g. "xn--", over-long labels)
        raise InvalidEgressUrl(InvalidUrlReason.MALFORMED) from e
    except httpx.InvalidURL as e:
        # httpx refuses some legacy IPv4 spellings (e.g. leading-zero octal); name them as such.
        if _legacy_ipv4(_authority_host(raw)) is not None:
            raise InvalidEgressUrl(InvalidUrlReason.ADDRESS) from e
        raise InvalidEgressUrl(InvalidUrlReason.MALFORMED) from e


def validate_url(raw: str, policy: AddressPolicy) -> httpx.URL:
    """Return the normalized URL, or raise ``InvalidEgressUrl`` with a reason.

    HTTPS only; no userinfo; allowed ports and hosts only; IP literals (including the legacy
    decimal, octal, hex, and short IPv4 forms) must be public. Hostnames are only checked
    here by name: their addresses are checked at connect time by ``GuardedNetworkBackend``.
    The fragment is dropped.
    """
    if len(raw) > MAX_URL_CHARS:
        raise InvalidEgressUrl(InvalidUrlReason.TOO_LONG)
    if _has_invalid_characters(raw, query_start=_authority_end(raw)):
        raise InvalidEgressUrl(InvalidUrlReason.INVALID_CHARACTERS)
    url = _parse(raw)
    if url.scheme != HTTPS:
        raise InvalidEgressUrl(InvalidUrlReason.SCHEME)
    if url.userinfo:
        raise InvalidEgressUrl(InvalidUrlReason.USERINFO)
    host = normalize_host(_decoded_host(url))
    if not host:
        raise InvalidEgressUrl(InvalidUrlReason.NO_HOST)
    port = DEFAULT_HTTPS_PORT if url.port is None else url.port
    if not policy.is_port_allowed(port):
        raise InvalidEgressUrl(InvalidUrlReason.PORT)
    host = _check_host(host, policy)
    if _is_hostname(host) and not _is_valid_dns_name(url.raw_host.decode("ascii")):
        raise InvalidEgressUrl(InvalidUrlReason.MALFORMED)
    if not policy.is_host_allowed(host):
        raise InvalidEgressUrl(InvalidUrlReason.HOST_NOT_ALLOWED)
    return url.copy_with(host=host, fragment=None)


def _check_host(host: str, policy: AddressPolicy) -> str:
    """Reject non-public IP literals; return the host, with legacy IPv4 forms in dotted form."""
    if _is_local_hostname(host):
        raise InvalidEgressUrl(InvalidUrlReason.LOCAL_HOSTNAME)
    literal = _legacy_ipv4(host)
    if literal is None:
        try:
            literal = str(ipaddress.ip_address(host))
        except ValueError:
            return host
    if not policy.is_allowed(literal):
        raise InvalidEgressUrl(InvalidUrlReason.ADDRESS)
    return literal


def _is_hostname(host: str) -> bool:
    return _legacy_ipv4(host) is None and ":" not in host


def _is_valid_dns_name(ascii_host: str) -> bool:
    """Reject empty or over-long labels and labels httpx's IDNA step let through."""
    name = ascii_host.lower().rstrip(".")
    if not name or len(name) > MAX_HOST_CHARS:
        return False
    return all(
        len(label) <= MAX_LABEL_CHARS and _LABEL_RE.fullmatch(label) for label in name.split(".")
    )

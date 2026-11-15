"""API key generation and hashing (B13).

Format: ``qmk_`` + 43 base62 characters. 62**43 > 2**256, so a key carries at least 256 bits
of entropy. Only ``HMAC-SHA256(pepper, key)`` is stored; the raw key is shown once.
"""

import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass, field

from pydantic import SecretStr

KEY_PREFIX_LITERAL = "qmk_"
KEY_BODY_LENGTH = 43
DISPLAY_PREFIX_BODY_CHARS = 4
_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
_KEY_RE = re.compile(rf"^{KEY_PREFIX_LITERAL}[0-9A-Za-z]{{{KEY_BODY_LENGTH}}}$")


@dataclass(frozen=True, slots=True)
class GeneratedKey:
    """A fresh key. ``raw`` must be shown once and never stored or logged."""

    raw: str = field(repr=False)
    key_hash: bytes
    key_prefix: str


def _base62(number: int, length: int) -> str:
    chars: list[str] = []
    for _ in range(length):
        number, rem = divmod(number, len(_ALPHABET))
        chars.append(_ALPHABET[rem])
    return "".join(reversed(chars))


def display_prefix(raw_key: str) -> str:
    """Non-secret prefix for listing keys (``qmk_`` plus 4 characters)."""
    return raw_key[: len(KEY_PREFIX_LITERAL) + DISPLAY_PREFIX_BODY_CHARS]


def is_well_formed(raw_key: str) -> bool:
    return _KEY_RE.fullmatch(raw_key) is not None


def hash_key(raw_key: str, pepper: SecretStr) -> bytes:
    return hmac.new(
        pepper.get_secret_value().encode(), raw_key.encode(errors="replace"), hashlib.sha256
    ).digest()


def generate_key(pepper: SecretStr) -> GeneratedKey:
    body = _base62(secrets.randbelow(len(_ALPHABET) ** KEY_BODY_LENGTH), KEY_BODY_LENGTH)
    raw = f"{KEY_PREFIX_LITERAL}{body}"
    return GeneratedKey(raw=raw, key_hash=hash_key(raw, pepper), key_prefix=display_prefix(raw))

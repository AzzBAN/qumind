"""AES-256-GCM encryption of the webhook secret at rest (B14).

``QUMIND_SECRET_ENCRYPTION_KEY`` format: URL-safe base64 of exactly 32 random bytes, e.g.
``python -c "import os,base64;print(base64.urlsafe_b64encode(os.urandom(32)).decode())"``.

Envelope: ``version (1 byte) || nonce (12 bytes) || ciphertext+tag``. The AAD is a fixed
label plus a caller-supplied ``context`` (the owning client_app_id bytes), so an envelope
copied to another row fails authentication.
"""

import base64
import binascii
import os
import re

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from pydantic import SecretStr

from qumind.core.auth.errors import InvalidSecretKeyError, SecretDecryptionError

ENVELOPE_VERSION = 1
KEY_BYTES = 32
NONCE_BYTES = 12
_AAD_LABEL = b"qumind.client_app.webhook_secret"
_HEADER_BYTES = 1 + NONCE_BYTES
# 32 bytes -> 43 url-safe chars + one "=" pad. Rejects whitespace and the standard "+/" alphabet.
_KEY_RE = re.compile(r"[A-Za-z0-9_-]{43}=")


def _load_key(key: SecretStr) -> bytes:
    value = key.get_secret_value()
    if _KEY_RE.fullmatch(value) is None:
        raise InvalidSecretKeyError
    try:
        raw = base64.b64decode(value.encode(), altchars=b"-_", validate=True)
    except (binascii.Error, ValueError) as e:
        raise InvalidSecretKeyError from e
    if len(raw) != KEY_BYTES:
        raise InvalidSecretKeyError
    return raw


def _aad(context: bytes) -> bytes:
    return _AAD_LABEL + b"\x00" + context


def encrypt_secret(plaintext: str, key: SecretStr, context: bytes) -> bytes:
    nonce = os.urandom(NONCE_BYTES)
    ciphertext = AESGCM(_load_key(key)).encrypt(nonce, plaintext.encode(), _aad(context))
    return bytes([ENVELOPE_VERSION]) + nonce + ciphertext


def decrypt_secret(envelope: bytes, key: SecretStr, context: bytes) -> str:
    if len(envelope) <= _HEADER_BYTES or envelope[0] != ENVELOPE_VERSION:
        raise SecretDecryptionError
    nonce = envelope[1:_HEADER_BYTES]
    try:
        plaintext = AESGCM(_load_key(key)).decrypt(nonce, envelope[_HEADER_BYTES:], _aad(context))
    except InvalidTag as e:
        raise SecretDecryptionError from e
    return plaintext.decode()

"""Webhook signature (A5): ``sha256=<hex>`` HMAC-SHA256 over ``timestamp + "." + body``.

``sign_payload`` is what Qumind sends; ``verify_signature`` is the reference receiver check
(client SDKs and tests use it): it compares with ``hmac.compare_digest`` and rejects a
timestamp more than five minutes away from now, in either direction.
"""

import hashlib
import hmac
import time

from qumind.core.errors import QumindError

__all__ = [
    "MAX_SIGNATURE_AGE_S",
    "SIGNATURE_HEADER",
    "SIGNATURE_PREFIX",
    "TIMESTAMP_HEADER",
    "InvalidWebhookSignature",
    "sign_payload",
    "verify_signature",
]

TIMESTAMP_HEADER = "X-Qumind-Timestamp"
SIGNATURE_HEADER = "X-Qumind-Signature"
SIGNATURE_PREFIX = "sha256="
MAX_SIGNATURE_AGE_S = 300


class InvalidWebhookSignature(QumindError):  # noqa: N818  # name mirrors its stable code
    code = "invalid_webhook_signature"
    default_message = "The webhook signature is not valid"


def _digest(secret: str, timestamp: str, body: bytes) -> str:
    message = timestamp.encode() + b"." + body
    return hmac.new(secret.encode(), message, hashlib.sha256).hexdigest()


def sign_payload(secret: str, timestamp: int, body: bytes) -> str:
    """The ``X-Qumind-Signature`` value for ``body`` sent at unix second ``timestamp``."""
    return SIGNATURE_PREFIX + _digest(secret, str(timestamp), body)


def verify_signature(
    secret: str,
    timestamp_header: str,
    signature_header: str,
    body: bytes,
    *,
    tolerance_s: int = MAX_SIGNATURE_AGE_S,
) -> None:
    """Raise ``InvalidWebhookSignature`` unless the headers match ``body`` and are fresh."""
    if not signature_header.startswith(SIGNATURE_PREFIX):
        raise InvalidWebhookSignature
    try:
        sent_at = int(timestamp_header)
    except ValueError as error:
        raise InvalidWebhookSignature from error
    if abs(time.time() - sent_at) > tolerance_s:
        raise InvalidWebhookSignature
    expected = SIGNATURE_PREFIX + _digest(secret, timestamp_header, body)
    if not hmac.compare_digest(expected.encode(), signature_header.encode()):
        raise InvalidWebhookSignature

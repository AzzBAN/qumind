import base64
import os
import uuid

import pytest
from pydantic import SecretStr

from qumind.core.auth.errors import InvalidSecretKeyError, SecretDecryptionError
from qumind.core.auth.secrets import ENVELOPE_VERSION, decrypt_secret, encrypt_secret

CTX = uuid.uuid4().bytes


def _key() -> SecretStr:
    return SecretStr(base64.urlsafe_b64encode(os.urandom(32)).decode())


def test_webhook_secret_round_trips_encrypted() -> None:
    key = _key()

    envelope = encrypt_secret("whsec-plain", key, CTX)

    assert b"whsec-plain" not in envelope
    assert envelope[0] == ENVELOPE_VERSION
    assert decrypt_secret(envelope, key, CTX) == "whsec-plain"


def test_nonces_differ_between_encryptions() -> None:
    key = _key()

    assert encrypt_secret("s", key, CTX)[1:13] != encrypt_secret("s", key, CTX)[1:13]


def test_tampered_envelope_fails() -> None:
    key = _key()
    envelope = bytearray(encrypt_secret("s", key, CTX))
    envelope[-1] ^= 1

    with pytest.raises(SecretDecryptionError):
        decrypt_secret(bytes(envelope), key, CTX)


def test_wrong_key_fails() -> None:
    envelope = encrypt_secret("s", _key(), CTX)

    with pytest.raises(SecretDecryptionError):
        decrypt_secret(envelope, _key(), CTX)


def test_unknown_version_or_truncated_envelope_fails() -> None:
    key = _key()
    envelope = encrypt_secret("s", key, CTX)

    with pytest.raises(SecretDecryptionError):
        decrypt_secret(b"\x09" + envelope[1:], key, CTX)
    with pytest.raises(SecretDecryptionError):
        decrypt_secret(envelope[:10], key, CTX)


def test_envelope_is_bound_to_its_context() -> None:
    key = _key()
    envelope = encrypt_secret("s", key, uuid.uuid4().bytes)

    with pytest.raises(SecretDecryptionError):
        decrypt_secret(envelope, key, uuid.uuid4().bytes)


_GOOD = base64.urlsafe_b64encode(bytes(32)).decode()


@pytest.mark.parametrize(
    "bad",
    [
        "change-me",
        "",
        base64.urlsafe_b64encode(b"short").decode(),
        _GOOD.rstrip("=") + "\n",  # stray whitespace
        _GOOD[:-1] + "!",  # stray character
        _GOOD.rstrip("="),  # missing padding
        _GOOD.replace("A", "+", 1),  # std-alphabet char in url-safe key
        base64.urlsafe_b64encode(bytes(33)).decode(),
    ],
)
def test_strict_key_decoding_rejects_anomalies_without_echoing_key(bad: str) -> None:
    with pytest.raises(InvalidSecretKeyError) as exc:
        encrypt_secret("s", SecretStr(bad), CTX)

    assert bad not in str(exc.value) or bad == ""


def test_valid_key_is_accepted() -> None:
    assert decrypt_secret(encrypt_secret("s", SecretStr(_GOOD), CTX), SecretStr(_GOOD), CTX) == "s"


@pytest.mark.parametrize("bad", ["change-me", "", base64.urlsafe_b64encode(b"short").decode()])
def test_invalid_key_material_is_rejected(bad: str) -> None:
    with pytest.raises(InvalidSecretKeyError):
        encrypt_secret("s", SecretStr(bad), CTX)
